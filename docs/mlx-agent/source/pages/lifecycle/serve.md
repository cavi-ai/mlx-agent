# Serve

## Shared instruction prefixes

A supervised MLX-LM endpoint can reuse a verified leading system instruction and its tool definitions across requests. Set `--shared-prefix-cache-mib` to 16–2048 with `--jit` and `--api-key-file` on both preview and confirmed launch. Everyone holding the endpoint key shares this prefix cache.

Reuse requires an exact match of the verified system tokens on the same worker. You can change the user message while keeping the same instructions. If a change to the instructions or tool definitions changes those tokens, the worker processes the new prefix in full. Requests without a supported instruction boundary use ordinary generation. Shared prefixes are unavailable when serving an adapter or a training receipt.

The worker keeps up to 128 prefixes within the configured KV cache budget. It skips any single prefix larger than the budget. If adding a prefix would exceed either limit, the worker evicts the least recently used prefixes first. Memory admission includes the cache budget, and unloading the worker releases the cache.

The supported runtime is MLX-LM 0.31.3 with MLX 0.32.0. The runtime and cache implementation must match the serving preview. Preview again after upgrading either one.

Run `mlx-agent inspect-host --runtime-eligibility --json` to check shared-prefix reuse, vision caching and M5 prefill. The report identifies missing runtimes and version, source, platform or interpreter mismatches without loading models.

### Choose concurrency from the incoming requests

Use `--auto-prefix-scheduling` when some bursts repeat a system prompt and
others use independent instructions. Include the flag in both the preview
and the confirmed launch. Choose at most one scheduling flag. With none
selected, the gateway uses the normal queue and concurrency limit.

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --api-key-file /private/endpoint.key --shared-prefix-cache-mib 256 --auto-prefix-scheduling --json
```

When one or two eligible requests from one caller are active, a repeat can
wait briefly for its matching request to finish. The worker can then reuse
the verified instruction tokens. Independent work keeps the configured
parallelism. Automatic scheduling preserves caller turns and queue order.

The gateway allows one hold per busy period and resets when idle. A new
prefix, another caller, a full queue needing space, a failure, cancellation
or the 250 ms deadline releases the hold. More repeats cannot extend it.
If the leading generation takes longer, the next request can start before
the prefix is available.

Check `queue.prefix_scheduling` for the selected mode and `queue.prefix_holds`
for the number of waits. Compare `inference_telemetry.cache_hits` and latency
on the same workload. A hold alone does not establish cache reuse.

### Keep a small cache useful across competing instructions

Use `--capacity-prefix-scheduling` for bursts that alternate between more
instructions than the shared cache can hold. Select it as the only scheduling
flag on both `serve start` or `serve ensure` previews and confirmed launches.

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --api-key-file /private/endpoint.key --shared-prefix-cache-mib 128 --capacity-prefix-scheduling --json
```

The gateway starts with automatic scheduling. With two distinct instructions
in flight from one caller, a third may exceed the estimated cache budget.
The gateway can then wait up to 5 ms for one of the next two requests to
repeat an active instruction. A match switches that burst to pairs.
When the queue head or the first repeat in a pair matches the request that
just finished, it can take the free slot while the other request runs. The
queue keeps the order of matching requests and the same limits on passing
waiting work as adaptive scheduling. Choose automatic scheduling to
preserve queue order.

Pairs end when the next four eligible jobs show no further reuse, the queue
drains or a competing caller needs service. A cancellation, failure or full
queue needing space also restores the configured limit. The 5 ms window
applies once per busy period. Adaptive waits for an active peer still have
their own 250 ms deadline.

The estimate uses model dimensions, two bytes per KV element and about four
serialized bytes per token. Templates, tools and language can affect the
estimate. Unknown dimensions fall back to automatic scheduling. The worker
still checks exact tokens and enforces the configured byte limit.
When an estimate is available, `queue.capacity_groups` counts switches to
pairs. Check actual cache hits, tail latency and memory on your own traffic.

### Schedule one request at a time

For queued work that alternates between more system prompts than the cache
can hold, try `--serial-prefix-scheduling` with `--shared-prefix-cache-mib`.
Include both flags in the preview and the confirmed launch.

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --api-key-file /private/endpoint.key --shared-prefix-cache-mib 128 --serial-prefix-scheduling --json
```

This option limits the endpoint to one active request. Compare time to first token and completed
requests per second on your workload before choosing serial operation.

After a successful request, the scheduler first selects the next caller by
deficit round robin. If the same caller has the next turn, the first matching
request among that caller's next four may run first. A waiting request can be
passed only once. Queue positions update after a promotion.

Scheduling compares short-lived digests of leading text system messages,
tool definitions and chat template options. The system messages must lead
directly into a user message. Requests larger than 256 KiB and unsupported
message layouts keep their places. The worker verifies the actual tokens
before reusing any cache entry.

### Group requests with reusable prefixes

Use `--adaptive-prefix-scheduling` for bursts that revisit several long system
prompts. Include it with `--shared-prefix-cache-mib` in both the preview and
confirmed launch.

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --api-key-file /private/endpoint.key --shared-prefix-cache-mib 256 --adaptive-prefix-scheduling --json
```

Adaptive scheduling allows at most two active requests and respects a lower
configured limit. When a caller has the queue to itself, the gateway looks
for likely matches among the next four eligible requests. It can wait for an
active peer to finish, then admit two matching requests together or let one
match run alone. The gateway sets a 250 ms deadline for each hold, then
resumes normal admission. A competing caller, cancellation or failed request
ends the hold early. The gateway never waits for a future request to arrive.

At most one group of up to two requests can pass a waiting request. The same
message, size and token verification rules as serial scheduling apply.
`queue.prefix_holds` counts decisions to leave one slot temporarily idle.
`queue.prefix_promotions` counts individual requests moved forward.

Size the cache for the model's key and value tensors. The same prompt length
can require different budgets on different models. Check cache hits, time to
first token, tail latency and requests per second together. For mostly unique
prompts or long generations, the default order may give better throughput.

## Prompt prefix cache

A JIT MLX-VLM endpoint can reuse the prompt prefix of an earlier request, so a growing agent
conversation prefills only its new tokens. Set `--prefix-cache-gib` to 1–64 with `--jit` on both
preview and confirmed launch. The worker starts with MLX-VLM automatic prefix caching resident in
memory only, bounded by that budget; nothing is written to disk. The budget is included in memory
admission. Responses report reused tokens as `cache_read_input_tokens`.

## Shared agent memory budget

`serve budget --json` reports the engine's shared memory policy. Configure a
64 GB limit with an 8 GB transient reserve using:

```sh
mlx-agent serve budget --limit-gb 64 --reserve-gb 8 --json
```

The reserve stays inside the limit, leaving 56 GB for admission. Reservations
count pending loads, resident model workers, active workspace and process
overhead. `--include-pid PID` includes an existing agent process and its family,
bound to that process's start identity; changing only the limits preserves those
bindings. Expired process bindings are removed automatically when their original processes and groups have ended. All values use decimal GB. Unknown accounting blocks new allocations.

### Per-route task job caps

Set `--memory-budget-gb` on a typed task route to cap each job's total memory,
including resident weights and workspace. The value is decimal GB (1–1024).
For example, preview a route with a 12 GB cap, then confirm that preview:

```sh
mlx-agent serve start --path /absolute/local/model --runtime tasks --port 8085 --memory-budget-gb 12 --json
mlx-agent serve policy --port 8085 --expected-pid <gateway-pid> --memory-budget-gb 16 --json
```

`serve policy` saves changes for subsequent jobs; an active job keeps its admitted
cap. Omission preserves the cap; `--clear-memory-budget` removes it. Saved
profiles accept `--memory-budget-gb` without Strata context or decoding settings
for task routes. Status exposes the cap as `memory_policy.model_memory_budget_gb`.
For Strata, the same option retains its model-allocation meaning.

With a shared agent budget configured, capped task routes and served text routes
can execute together. The sum of resident memory, job reservations, external
agents and process overhead must fit admission. A job reserves its full cap or
fails with `agent_memory_budget_exceeded`; it never silently receives a smaller
cap. A cap below the model and workspace estimate fails with
`job_memory_cap_exceeded`. Increase the route cap or retry after another job
finishes. System-headroom checks still apply. `serve budget --json` reports the
accounted totals and each active allocation's `execution_bytes` ceiling.
Observed allocations consume that reservation, avoiding a second charge as a
worker grows. Completion releases workspace while retaining any idle weights.

An uncapped task reserves its model and workspace estimate, not the remaining
pool. The remaining capacity only bounds its MLX memory guideline, so other
jobs that fit beside it are admitted. Memory admission decides concurrency for
every model job with a weight estimate: served text routes, typed task routes,
durable tasks and `convert` inference verbs reserve their estimate and run
beside each other while system headroom and any shared budget allow. Without a
shared budget, system headroom alone decides. Conversion, training, laboratory
runs and models whose weights cannot be measured still require exclusive
ownership. Each shared execution persists its process identity and worker group separately;
orphaned groups retain ownership until confirmed stopped. Legacy ownership
records continue to block admission while their owner or group may be alive.

Typed workers receive an [MLX memory guideline](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html)
before executing a job, leaving 512 MB of the admitted capacity for process
overhead. This setting is advisory during graph evaluation. Allocation failures
are returned as job errors. When a shared agent budget is configured, the gateway
also observes process-family memory and stops its own model worker on a measured
breach. This policy does not control unrelated applications or
replace system-headroom checks. Existing servers must be restarted on a supporting
engine to participate; installing newer source does not update a running process.

Gateway status includes `last_memory_failure`, the most recent admission refusal or
guard failure with available numeric measurements. Missing measurements are `null`;
the record remains available after the worker unloads.

Serve launches local MLX servers from a reviewed plan. Use `mlx_lm` for text,
`mlx-vlm` for vision/language models, or `strata` for prepared compatible GGUF
profiles. `auto` selects typed job serving for
supported classifiers, text embeddings, speech, music, image, video and 3D models. Ollama and LM Studio manage their
own servers.

## Start and inspect

```bash
python3 scripts/mlx-agent serve start --repo <repo> --runtime mlx_lm --port 8080 --json
python3 scripts/mlx-agent serve start --repo <repo> --runtime mlx_lm --port 8080 --confirm --preview-hash <hash> --json
python3 scripts/mlx-agent serve status --json
python3 scripts/mlx-agent serve stop --port 8080 --json
```

Review `data.plan` and its `preview_hash` before confirming with identical
arguments. The source must be cached; use `--path /absolute/local/model`
instead of `--repo` for another local directory. The runtime executable must
already be installed, and the port must be free and unclaimed by wired configs.
Binding is loopback-only.

Eager MLX-LM with `--path` checks `/health` after model load; it needs no Hub cache.

A receipt records the PID, arguments, port, and log. Status cross-checks receipts
against live processes; an accepted launch is not proof the model finished loading.
Stop verifies process ownership against the receipt before signaling it.
If you supplied `--receipts-dir`, use the same base for status and stop.

### Serving Inkling 2 Mini

Install the [`mlx-vlm` backend](backends.md) using mlx-agent under Python 3.12.
Review the first command's plan and use its hash to confirm.

```bash
mlx-agent backend install mlx-vlm --json
mlx-agent backend install mlx-vlm --confirm --preview-hash <hash> --json
mlx-agent backend list --json
```

After the backend is installed, download
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
with [Intake](intake.md) or use its existing local snapshot. The original
checkpoint takes about 20 GB on disk and serves text and image inputs without
conversion. The model card recommends at least 32 GB of unified memory.

```bash
mlx-agent serve start --repo thinkingmachines/Inkling-2-Mini --runtime auto --jit --port 8083 --json
mlx-agent serve start --repo thinkingmachines/Inkling-2-Mini --runtime auto --jit --port 8083 --confirm --preview-hash <hash> --json
```

Use the serving plan's hash for the second command. Send requests to
`http://127.0.0.1:8083/v1/chat/completions`. The first request waits for the
model to load. Use `--path` instead of `--repo` for a snapshot outside the
default Hugging Face cache.

### Serving options

For text LoRA serving, add `--adapter-path /absolute/local/adapter` to both
preview and confirmation. The directory must contain valid `adapter_config.json`
and `adapters.safetensors` files without symbolic links. The preview binds both
files' content hashes and sizes. Supervised eager and JIT startup recheck them; a changed
adapter requires a fresh preview. Receipts and status retain the adapter path and
reviewed identity separately from the base model. Historical receipts can expose
an adapter path without a content identity; unavailable historical JIT configuration
is reported as `adapter_status: unknown`. Direct `--launchd` plists retain their
existing deferred-launch behavior; these worker-load checks apply to supervised
serving.

## Duplicate model serving

A managed model can have one serving endpoint by default, including while a JIT
endpoint has unloaded its weights. Starting another endpoint for the same local
artifact returns `model_already_served` with available connection details. Check
that the endpoint supports your request and use its existing authorized key.
Standalone managed inference reports when another model operation is in progress
or returns the existing service details. If ownership cannot be established,
inspect the existing service and its processes before retrying.

Workflow previews share one scan of existing services across roles that lack a
current claim. Each role still checks its own claim. Starting a model checks
ownership again using receipts, gateway configuration and process identity.
These checks work even when a gateway cannot report its memory state.
Use `serve discover` to inspect that state.

Choosing `mlx_lm` or `mlx-vlm` checks just that backend's installed model types.
An unreadable vision package, for example, cannot block an explicit text plan.
The `auto` and `tasks` choices inspect all backends to identify the model's task.

Each workflow preview or stage estimate shares successful backend checks across
roles. Each role still checks its own model files and profile.
After installing or removing a backend, run the preview again to see the change.
Activation rechecks the backend before starting each role.

To allow multiple instances of a specific local model, review and confirm an exact
path or cached repository selector. The policy applies to the current user and
leaves authentication and memory admission in effect:

```sh
mlx-agent serve duplication-policy --allow-model /absolute/model --json
mlx-agent serve duplication-policy --allow-model /absolute/model --confirm --json
mlx-agent serve duplication-policy --clear --confirm --json
```

Repeat `--allow-model` to replace the allowlist with multiple exact models. The
policy starts empty; `serve duplication-policy --json` shows its current value.
The same ownership check applies to managed deferred launches.

## Discover running services

`serve discover --json` reports services across registered receipt locations and
live MLX Agent gateways owned by the current user. New launches register their
receipt location in the per-user service index. Repeat `--receipts-dir PATH` to
include another known location. Discovery is read-only; each result includes its
receipt location, process identity and reported model residency. An unloaded JIT
gateway can remain available to clients.

On macOS, discovery looks for unregistered gateways in the current user's
processes. It reads argument boundaries directly, so spaces in receipt paths
are preserved. If the native lookup is unavailable, discovery falls back to
`ps` within the same two-second scan budget. Other platforms use `ps`.

Each discovery pass checks process start times and commands in batches of up
to 50 receipts across locations. After reading ownership records, discovery
checks the owners again in a fresh batch. It retries missing process details
individually within the same deadline. If the process, receipt or ownership
record changes during verification, the service stays visible with a null
`service_id` and no `endpoint`. Refresh discovery before using that service.

Invalid process IDs and incomplete scans appear in `errors` alongside the
services found. Discovery examines up to 400 directory entries and reports
up to 50 service receipts per location. Other files count toward the scan
limit. The live gateway scan reports incomplete results if it runs out of
time or exceeds 65,536 processes, 32 distinct locations or two million
argument bytes (two million characters of output with `ps`). Resolve any
reported errors before starting another copy of a model.

Discovery skips missing registered receipt directories before applying its
32-location limit. Explicit locations and live gateway locations are still
checked, and corrupt or unsafe registrations remain errors. The index scan is
bounded. Registration removes only records whose receipt roots are missing. If
ownership discovery reaches the index limit at startup, it can prune one bounded
batch of missing roots and retry. Remaining limit or safety errors block admission.

Use the result's `receipts_dir` for controls. `--expected-pid` and
`--expected-start` bind stop, unload and policy changes to the selected process;
a changed process is refused. Errors from an unavailable location are reported
separately from services found elsewhere.

## Front door

`serve front-door` puts one authenticated loopback port in front of every
discovered route that verifies the same API key. MLX Agent can manage the
shared key from the CLI. Choose an existing private directory outside the
model tree and create the file once.

```bash
key_file=/absolute/private/model.key
mlx-agent serve key create --api-key-file "$key_file" --json
mlx-agent serve key inspect --api-key-file "$key_file" --json
mlx-agent serve front-door --port 8090 --api-key-file "$key_file"
```

Pass the same `--api-key-file` to each route's `serve start` preview and
confirmed launch. A client that already manages the secret can pass its
verification digest with `--api-key-sha256`. The front door lists only live JIT gateways and typed
endpoints whose receipts record that key digest. Routes without a key, with
another key or with a changed process are never listed or forwarded to.
Repeat `--receipts-dir PATH` to include locations outside the service index.

`GET /v1/models` names each route by its model directory, or by its Hub
repository for a cached snapshot, without local paths. A name served by more
than one route is withheld and refused with `ambiguous_model`. Requests to
`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and `/v1/responses`
go to the JIT gateway serving `model`; `/v1/embeddings` goes to a typed
endpoint that advertises `embedding`, and `/v1/systemone` to one that
advertises `classification`. The request body and the client's
credential are forwarded unchanged and the route checks the key again.
Responses, including event streams, are relayed as they arrive.

Route discovery refreshes at most once per cache interval during normal traffic.
The front door serves the last complete table during a refresh or brief discovery
failure. If a refresh worker cannot start, a subsequent request can retry after
the refresh interval. The previous table still expires after 30 seconds.
If a route refuses a connection, the front door can refresh and connect
to its replacement before sending the request. A request already sent is never
replayed.

The front door closes the upstream connection when the client disconnects. Set
`MLX_AGENT_RELAY_HEADERS_SECONDS` (default 600),
`MLX_AGENT_RELAY_IDLE_SECONDS` (default 120), or
`MLX_AGENT_RELAY_TOTAL_SECONDS` (default 3600) in the front door or gateway
process environment to change its response deadlines. Each accepts a positive
value up to 86,400 seconds. A timeout before response
headers returns HTTP 504. A timed-out stream closes without a completion event.

The front door applies the same key, Host and Origin checks as a gateway.
`GET /health` stays open. Routes own model loading, memory admission and
stored response reads.

Submit `POST /v1/tasks` with `kind` and `parameters`. Choose a `model` or
`role` when several routes support the same kind. The front door consumes
these selectors and forwards only the task fields. Use the returned ID on
the same port for status, results, artifacts and cancellation. Polling
retains the worker’s queue headers. Retry an incomplete lookup after 503
or 504. A completed search for a missing task returns 404.

An application that owns the front door as a child process adds `--json` and
`--watch-parent`:

```bash
mlx-agent serve front-door --port 8090 --api-key-sha256 DIGEST --json --watch-parent
```

`--json` prints one `serve-front-door` result line once the port is
listening, with `state`, `port`, `api_base` and `pid`. A startup failure
prints an error result and exits with status 2: `front_door_port_unavailable`,
`front_door_key_unavailable`, `front_door_parent_unavailable` or
`front_door_invalid_limits`.
`--watch-parent` stops the front door when the launching process exits.
SIGINT and SIGTERM stop it with exit status 0.

## Serve a trained adapter

Use a completed LoRA receipt to select the base snapshot and adapter together:

```bash
python3 scripts/mlx-agent serve start --training-receipt /absolute/path/training.json --runtime auto --port 8080 --json
python3 scripts/mlx-agent serve start --training-receipt /absolute/path/training.json --runtime auto --port 8080 --confirm --preview-hash <hash> --json
```

The receipt must record completed training, the pinned base file identity and
matching adapter content hashes. The preview captures the receipt bytes as well
as both artifacts; changes require a new preview. Do not combine the receipt with
`--repo`, `--path` or `--adapter-path`. This text LoRA flow uses MLX-LM and supervised
startup; direct `--launchd` is refused. JIT rechecks the same binding on each load
and includes adapter tensors in its memory estimate. Completion is not a model
quality verdict. New training previews record absolute adapter destinations;
relative paths in older receipts resolve from the invocation's working directory
and still have to match the recorded content hashes.

## M5 prompt acceleration

Add `--m5-prefill` to both the preview and confirmation to try the experimental
Q4 prompt kernel with MLX-LM. The default remains native MLX. The kernel applies
to inference-only Qwen2 MLP projections with FP16 activations, affine 4-bit weights,
group size 64 and dimensions divisible by 64, when a batch has at least 64 rows.
It retains the original quantized weight storage. Inputs with fewer than 64
rows use native MLX.

This path requires an M5 GPU (`applegpu_g17s`), macOS 26, MLX and mlx-metal 0.31.1,
and mlx-lm 0.29.1. Unsupported hardware, dependencies, models and input layouts
retain native execution. A compiler failure during model preparation also retains
the original model. LoRA adapters are excluded. The first load compiles the selected
matrix shapes; it can take longer. Performance depends on prompt and model shape.

The preview and receipt record `prefill_kernel`: the requested profile, dependency
versions and bundled source hashes. This records configuration, not proof that a
particular request used the kernel. The serve log reports the adapted layer count.
The adapter wraps only an MLX-LM entrypoint installed alongside the current Python
with a matching interpreter. Other or unavailable entrypoints retain their exact
native launch arguments and record `adapter_enabled: false`; no alternate Python
environment is selected. Other serving runtimes reject this MLX-LM-only option.
Changed source or dependencies require a fresh preview; each JIT worker checks the
same fingerprint before loading. No runtime source or model code is downloaded.

## Repeated-image acceleration

Add `--vision-cache` to both preview and confirmation to reuse image features
across questions about the same image on dense and MoE Qwen3-VL models.
It preserves all DeepStack features and uses the installed MLX-VLM
0.8.0+111ac66 backend with MLX/MLX-metal 0.32.4, MLX-LM 0.32.2, NumPy 2.5.3 and
Transformers 5.25.0.
The image encoder and model processor keep their native calculations and
resolution; text embeddings, position data, KV caches and generation remain
request-specific.

The cache holds at most 20 entries and 128 MiB of feature tensor data, including
DeepStack tensors, in worker memory. Unloading the worker releases it; no image
or cache files are written.
Keys include processed pixel content, dtype, shape and image layout, so changing
an image at the same URL cannot reuse stale features. Unsupported models,
training and adapters retain native processing.

The preview, receipt and status record `vision_profile`. Its fingerprint binds
the adapter and installed runtime sources. Changed source or dependencies require
a fresh preview. The wrapper uses the backend's own Python in isolated mode;
unavailable or incompatible backends keep their native launch arguments. Logs
report cache hits, retained tensor bytes and encoder calls. This option requires
`mlx-vlm`; other runtimes reject it.

MLX-VLM serves Moondream3 models through the same isolated server, which sends
Moondream3's query layout for text-only and image requests. The feature cache
stays off unless `--vision-cache` is given.

## Code-edit acceleration

Add `--prompt-lookup` to both preview and confirmation for code edits that reuse
source text from the prompt. With client temperature zero, the server proposes
continuations from repeated prompt sequences and verifies them with the target
model before emitting them. It indexes only the last 8192 prompt tokens. No draft
model or new weights are required. Native batching remains the default when the
option is omitted.

In this mode, plain greedy requests run one at a time. Sampling, logit penalties or
biases, logprobs, adapters and draft models retain native generation. Seeds retain
the pinned runtime's temperature-zero argmax behavior. Only
ordinary KVCache states use lookup; rotating, quantized and hybrid caches retain
native generation. Prompt cache reuse, stop tokens and cancellation retain the
server's token alignment. Each request first measures two target single-token
verification calls. M5 GPUs (`applegpu_g17s`) then start with up to 32 proposed
tokens; other GPUs start with four and retain an eight-token limit. Partial
acceptance shrinks the window; full acceptance grows it within the device limit.
Two consecutive rejected proposals, four unprofitable verification blocks, a
single block costing over twice the calibrated per-token target time, or an
absent prompt match hand the remaining generation to native decoding. M5 lookup
searches up to eight initial output tokens for a copied prefix, allowing short
output wrappers before code. Other GPUs retain a three-token search. Cost
decisions use target verification time per emitted token; they do not establish
a comparative speedup over native generation. Logs retain proposed/accepted
tokens, native tokens and the fallback reason. Performance depends on copied
text; keep this option off for concurrent chat workloads.

The request loop waits briefly on an empty queue to leave CPU time for response
delivery and other applications. New arrivals wake the loop immediately.

The supported runtime is macOS with MLX and mlx-metal 0.31.1 and mlx-lm 0.29.1.
Other dependency versions use native MLX. Like `--m5-prefill`, this option wraps
only the current interpreter's own entrypoint, records source and dependency
hashes (`decode_profile`) and requires a fresh preview if they change. A foreign
entrypoint retains its native arguments and records `adapter_enabled: false`.
Other serving runtimes reject the option. It can be combined with `--m5-prefill`.

## SSD-tiered MoE serving

Add `--ssd-moe-expert-memory-gb` (a finite value from `0.1` to `4096` GB) to
preview and confirm a JIT MLX-LM endpoint that pins dense weights in Unified RAM
and streams routed Mixture-of-Experts (MoE) experts from local SafeTensors
shards through a fixed-budget 2Q cache:

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/moe-model --runtime mlx_lm --jit --ssd-moe-expert-memory-gb 12 --json
python3 scripts/mlx-agent serve start --path /absolute/local/moe-model --runtime mlx_lm --jit --ssd-moe-expert-memory-gb 12 --confirm --preview-hash <hash> --json
```

This option requires `--runtime mlx_lm` (or `--runtime auto` resolving to
`mlx_lm`) and `--jit`, and can also be stored in a named profile via
`serve profile save --ssd-moe-expert-memory-gb <gb>` for reuse with
`serve start --profile` or workflow sets. It cannot be combined with `--adapter-path`,
`--training-receipt`, `--m5-prefill`, `--prompt-lookup`, `--vision-cache`, or
`--shared-prefix-cache-mib`.

During preview, `mlx-agent` reads the local `.safetensors` JSON headers.
Preview refuses non-MoE checkpoints, checkpoints with additive expert projection
biases, and budgets that classify as `insufficient_ram`. Local `--path`
directories reject symbolic links; `--repo` permits Hugging Face Hub snapshot
symlinks confined to the sibling `blobs/` directory.

Tiered memory admission accounts for pinned dense weights, the expert cache,
and staging for an I/O-sized batch of expert weights, plus KV cache and runtime
headroom. The worker evaluates each batch before loading the next.
The preview, worker config, receipt, and status record `ssd_moe_profile`,
including the runtime source fingerprint, tier classification, layout, and
estimated resident bytes. Changed runtime sources or dependencies require a
fresh preview. Like `--m5-prefill`, the wrapper wraps only a matching
current-interpreter `mlx_lm.server` entrypoint; foreign or unavailable
entrypoints retain native launch arguments with `adapter_enabled: false`. See
[SSD-tiered MoE expert streaming](../reference/ssd-moe-tiering.md) for indexing,
tier policy, and inspection details.

## Splash

`--runtime splash` serves local weights through an installed Splash 1.7.0 or
later launcher (`brew install incoai/tap/splash`; Apple M3 or newer, macOS 26.4
or later). Serve finds `splash` through `MLX_AGENT_SPLASH`, `PATH`, Homebrew and
`~/.local/bin`, and never installs it. An older launcher is refused with
`splash_version_unsupported`; upgrade it with `brew upgrade incoai/tap/splash`.
Splash 1.7 verifies draft trees and prompt-lookup chains in one decode pass and
stores cached recurrent states as int8 codes, about a third of their 1.6 size.
Persistent caches written by 1.6 start cold once after the upgrade.

```bash
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime splash --json
python3 scripts/mlx-agent serve start --path /absolute/mlx/model --runtime splash --json
python3 scripts/mlx-agent serve start --repo mlx-community/Qwen3.8-27B-4bit --runtime splash --json
python3 scripts/mlx-agent serve start --path /absolute/model.gguf --runtime splash --splash-draft-model /absolute/draft --splash-max-memory-gb 48 --splash-max-context 65536 --json
```

`--path` selects a GGUF file or any part of a split GGUF, a directory holding
one GGUF model, a quantized MLX directory, or a prepared Strata profile, whose
GGUF is served unchanged. Every split part must be present. `--repo` serves the
cached Hugging Face snapshot of an MLX or GGUF repository. Weights are linked
in place, never copied or converted. The server runs with `--offline` on
`127.0.0.1` and lists the model under its `--repo` ID, or as `local/<name>`
for `--path`.

Splash serves the Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-122B-A10B and
Qwen3.8-Flash-Next families and their fine-tunes. MLX weights must be
quantized (affine 2–8 bits, mxfp4 or nvfp4). Every model decodes with its
family's DFlash2 draft: pass `--splash-draft-model`, or keep the family's
draft in the Hugging Face cache. Splash refuses to start without one.
`convert scan` reports each quantized MLX output's Splash family, as Splash's
engine checks its configuration.

Qwen4-35B-A3B requires [Splash 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6)
or later. Cache the MLX checkpoint and its RadixArk DFlash2 draft before serving:

```bash
hf download mlx-community/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2
python3 scripts/mlx-agent serve start --repo mlx-community/Qwen4-35B-A3B-4bit --runtime splash --json
```

Review the preview and repeat the serve command with
`--confirm --preview-hash <hash>`.

- `--splash-draft-model` selects a local DFlash2 draft directory
  (`config.json` with `dflash_config`, and safetensors weights).
- `--splash-max-memory-gb` caps Splash memory in decimal GB (1–1024).
- `--splash-max-context` caps context in tokens (512–1,010,000). Gateway status reports the configured limit and, while loaded, the effective limit when the Splash worker reports it.
- `--thinking off` sets the default reasoning effort to `none`.

Server tuning, each passed to Splash unchanged and omitted for Splash's own
default:

| Option | Values | Effect |
|---|---|---|
| `--splash-verify-rows` | `auto`, `all` | `all` verifies every draft row so greedy and seeded output repeats run to run; `auto` picks rows by measured cost and is faster. |
| `--splash-cached-states` | `int8`, `exact` | `exact` keeps cached recurrent states at full precision, at about three times the memory and SSD space. |
| `--splash-kv-format` | `int8`, `bf16` | `bf16` avoids KV quantization at about twice the KV memory. |
| `--splash-reasoning-effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | Sets the effort of every request, whatever the client asks; `none` turns thinking off. Not combined with `--thinking off`. |
| `--splash-thinking-budget` | 0–1,010,000 tokens | Caps the thinking of a request that sets no budget of its own. |
| `--splash-persistent-cache` | flag | Keeps the SSD prompt cache across restarts, so follow-up turns skip prefill after a restart. |
| `--splash-max-cache-disk-gb` | 0–4096 decimal GB | SSD prompt cache quota; `0` turns the cache off. |
| `--splash-project-cache` | lowercase project name | Names the persistent SSD cache for a keyed project endpoint. |
| `--splash-max-cache-disk-writes-gb` | positive decimal GB | Limits daily writes to a named project cache. |
| `--splash-expert-memory-gb` | positive decimal GB (≤4096) or `off` | Fixed RAM store for routed MoE experts streamed from SSD (Splash 1.7.6+); `off` loads all experts into RAM. |
| `--splash-ple-memory-gb` | positive decimal GB (≤4096) or `off` | RAM row cache for PLE n-gram tables streamed from SSD (Splash 1.7.6+); `off` loads the whole table into RAM. |
| `--splash-sparse-kv-memory-gb` | positive decimal GB (≤4096) | RAM cache for SSD-backed block-sparse KV blocks (Splash 1.7.6+). |
| `--splash-weights` | `original`, `auto` | Weight loading format (Splash 1.7.6+): `original` keeps stored precision; `auto` loads BF16/F16 projections, experts, and output head as Q8_0. |
| `--splash-chat-template` | file | A local Jinja chat template used in place of the model's own. |

A named project cache requires JIT, an API key file or digest, and explicit positive disk and write caps. Use a dedicated keyed endpoint for the project and give its key only to profiles joining that project. Persisted cache state can include conversation data. Start the endpoint from a receipts location whose directory path is protected against changes by other users. On macOS, the cache path must also be free of ACL entries that grant access. Splash's native defaults apply to options left unset.

```bash
python3 scripts/mlx-agent serve start --path /absolute/mlx/model --runtime splash --splash-verify-rows all --splash-reasoning-effort low --splash-thinking-budget 4096 --splash-persistent-cache --json
```

The preview binds the launcher, its reported version, and the content of the
target, draft and chat template files; a change requires a fresh preview. Splash rejects
adapters and releases idle weights itself. Stop signals
the receipt's process group and waits 20 seconds before a forced kill, since
Splash gives its engine 15 seconds to exit. When startup fails after the launcher replaces itself, the gateway checks the owned process birth and group before stopping it and releasing its execution lease.

`--jit` serves a Splash model directory or Strata profile through the
load-on-request gateway, so `--api-key-sha256` and the front door work as
for the other runtimes:

```bash
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime splash --jit --api-key-sha256 <digest> --splash-max-memory-gb 54 --json
```

The gateway starts Splash's own Python launcher with a fresh worker key in
`SPLASH_API_KEY` and its process ID in `SPLASH_APP_PID`, so Splash stops when
the gateway exits. Requests reach Splash under its served name. Memory
admission reserves `--splash-max-memory-gb` when it is set, otherwise the
target and draft weight estimate described under cold-load admission. With
`--admission-basis estimate`, a set limit stays Splash's memory limit and
admission reserves the weight estimate, bounded by that limit.

## Load on request

JIT keeps an endpoint reachable without retaining a loaded model worker:

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --port 8080 --jit --json
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --port 8080 --jit --confirm --preview-hash <hash> --json
python3 scripts/mlx-agent serve status --json
python3 scripts/mlx-agent serve unload --port 8080 --expected-pid <gateway-pid> --json
```

`/v1/models` stays available while unloaded. Chat/completion requests start one
owned worker from the confirmed local files using Hugging Face offline settings.
Concurrent cold requests share the load. Unload releases the worker and keeps
the gateway reachable; active requests, including streams, block it. Changed
model files need a new serve plan.

The gateway waits for the worker's reply to start without a deadline, including
unstreamed answers that the worker sends only when generation finishes. A
client that disconnects before the reply starts ends its request. Streamed
Messages answers turn the worker's prompt-progress keepalives into `ping`
events, and streamed Responses answers pass them on as SSE comments.

Status reports gateway liveness and `model_state` separately, and the loaded
worker's `worker_port`. Stop terminates
the owned gateway/worker process group. The gateway serves its selected model
and rejects request-time adapter/draft-model overrides.

JIT rechecks the adapter before and after each worker load, including after
unloading. Older adapter gateways without a recorded content identity require
a fresh serve preview before loading another worker.

### OpenAI Chat Completions

The JIT gateway forwards `POST /v1/chat/completions` and `POST /v1/completions`
to the worker and returns answers in the OpenAI shape: every tool call has an
id, and an `index` when streamed; a turn that calls tools ends with the
`tool_calls` finish reason; and unstreamed answers do not end with the model's
end-of-sequence token, which `mlx_lm` 0.29.1 leaves in place. Worker errors
pass through unchanged.

### Request defaults and usage

Managed chat gateways accept `--system-prompt`, `--default-temperature` (0–2)
and `--default-top-p` (0–1) with `serve start --jit`. The system prompt is bounded
to 8,192 UTF-8 bytes. These settings participate in serve preview and confirmation.
Sampling defaults fill omitted fields. A default system prompt is added only to
chat requests without a system or developer message; explicit client settings take
precedence. Typed task endpoints do not accept these defaults.

`serve status` includes `request_defaults` for a gateway, with a system-prompt
SHA-256 instead of its text. Its `inference_telemetry` schema 1 reports counters
for that gateway process: accepted, completed, failed and measured requests;
reported input/output tokens; and the latest response duration and output rate.
For admitted requests, `response_seconds` starts at queue entry and includes
worker loading and response time. The output rate uses this whole duration.
Requests rejected or cancelled before admission leave the counters unchanged.

In `last_request`, `wait_seconds` runs from queue entry until a worker accepts
the request. For streams, `first_token_seconds` runs from the same queue entry
until the first generated text. The prompt and decode rates measure separate
stages. `prompt_tokens_per_second` uses the time from worker acceptance to
first output, and `decode_tokens_per_second` counts subsequent tokens over
the remaining time. Unstreamed replies report `null` for these streamed fields.
Queue wait stays out of the service duration used to estimate future waits.

`queue.prefix_promotions` counts changes in dispatch order. To check actual
reuse, inspect `inference_telemetry`. Only successful replies with a valid
`usage.prompt_tokens_details.cached_tokens` count toward
`cache_measured_requests`. For that subset, `cache_hits` counts requests with
positive reuse and `cached_tokens` and `uncached_tokens` sum prompt tokens.
Those three totals are `null` until a worker reports cache usage.

`last_request` includes both token counts and, for measured streams,
`uncached_tokens_per_second`. The prefill estimate uses the uncached count
when available and falls back to the full prompt count for workers that
omit cache usage. A fully cached prompt adds no prefill speed sample.

Token totals include only completed replies with valid worker-reported usage.
`measured_requests` identifies that subset; missing usage is `null`, not an estimate
or a zero. Stream observations do not request extra usage or change forwarded
responses. Counters reset with the gateway process and retain numeric measurements
only. Status uses the existing protected control endpoint. Direct workers and
external hosts that do not report these metrics remain unavailable.

### Anthropic Messages API

The JIT gateway also answers `POST /v1/messages` in the Anthropic Messages
format, streamed and unstreamed, by translating to the worker's
`/v1/chat/completions`. Text, system prompts, custom tools (`tool_use` and
`tool_result`), `max_tokens`, `temperature`, `top_p`, `top_k` and
`stop_sequences` are carried over; usage reports input, output and cached
prompt tokens when the worker provides them. With `mlx-vlm`, user messages can
include image blocks with a base64 source (JPEG, PNG, GIF or WebP) or an HTTP(S)
URL. Text and image order is preserved. Image resolution follows the selected
model's processor. Requests the local runtime cannot
honor are refused with an `invalid_request_error`: images on text runtimes,
document content, image file IDs, images in system, assistant or tool-result content,
non-custom tools, forced `tool_choice` (`any`, `tool`) and other parameters.
`tool_choice: none` sends no tools. Tool-use ids come from the worker, or are
generated when it gives none. The model name must be the gateway's model.

### OpenAI Responses API

The JIT gateway also answers `POST /v1/responses`, streamed and unstreamed, by
translating to the worker's `/v1/chat/completions`. `instructions`, text
message items (`developer` messages become system messages), `function` tools and
namespaced function tools,
`function_call` and `function_call_output` items, `max_output_tokens`,
`temperature` and `top_p` are carried over. Streams emit `response.created`,
output item, content part, text and function-call argument events, then
`response.completed`, or `response.incomplete` when the token limit stops the
answer. `parallel_tool_calls`, `prompt_cache_key` and `client_metadata` are
accepted without changing generation; an empty `reasoning` object and
`include: ["reasoning.encrypted_content"]` are accepted because no reasoning
items are produced. With `mlx-vlm`, user message content can include
`input_image` items with an `image_url` containing an HTTP(S) URL or a base64
image data URL. Text and image order is preserved; image detail hints are
forwarded to the worker, whose model processor controls resolution.
Images on text runtimes, image file IDs, images outside user messages, file
content, other tool types, `strict`
function schemas, reasoning controls, structured text formats, forced
`tool_choice` and other parameters, including `previous_response_id`, are
refused with an `invalid_request_error`.

Background requests complete before the response returns. Responses created
with `store` (the default) are kept in gateway memory, the most recent 64, and
`GET /v1/responses/<id>` returns them until the gateway stops.

## Memory policy

### Strata model budgets

On Apple silicon, install [Strata Terminal 0.2.42](https://github.com/Niko1221/Strata/releases/tag/v0.2.42)
and run `strata update --want-engine` to install the signed Metal engine. The
Strata worker uses the bundled Control and Metal engine build 0.1.94. It prepares
a temporary pack from the local GGUF shards when the model loads. With MTP
selected, it also packs the local draft-head weights.

For a prepared Strata GGUF profile, add `--memory-budget-gb` to its JIT preview
and confirmation. The estimated total includes dense weights, expert storage,
context and runtime working memory. Choose `--strata-decoding plain` (the default),
`lookup` (verified guesses copied from earlier prompt text), or `mtp` (verified
guesses from prepared draft-head weights). Lookup loads no draft-head weights;
MTP is loaded and budgeted only when selected. The legacy
`--strata-speculation on|off` switch remains available.

Paged MTP budgets use the supported draft head's packed weights and float16
scales to size the expert cache. The minimum startup allowance still covers
head loading before the cache is populated. Resident loading retains its full
draft-file allowance; unrecognized head layouts use that allowance for paging too.

```bash
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime strata --jit --memory-budget-gb 24 --strata-context-tokens 16384 --min-headroom-gb 24 --unload-under-pressure --json
```

Use different budgets for shared work or dedicated inference. The planner keeps
the faster resident path when it fits; otherwise it assigns a fixed expert cache
and reads other experts from disk. Workers disable separate conversation parking,
GPU keepalive and array wiring. A budget is an allocation estimate, not a hard process-RAM
limit. OS headroom remains a separate admission and pressure guard.

### Saved serving settings

Save named settings for shared work or dedicated inference. Profiles
contain headroom, residency and execution-wait settings; choose the model
and endpoint when starting. Strata profiles can also include a model budget,
context and decoding settings. Splash profiles can include `--splash-max-memory-gb`
and `--splash-max-context` startup limits and every Splash tuning option except
`--splash-chat-template`; they cannot be combined with a model budget or Strata
settings. SSD-MoE profiles can include `--ssd-moe-expert-memory-gb` (`0.1`–`4096` GB)
for JIT MLX-LM endpoints and workflow members; they cannot be combined with
Splash or Strata settings. Options given at start override the profile. Settings stay under the
selected receipts directory.

```bash
python3 scripts/mlx-agent serve profile save shared --memory-budget-gb 24 --min-headroom-gb 24 --strata-decoding lookup --json
python3 scripts/mlx-agent serve profile save working --min-headroom-gb 24 --idle-timeout 600 --execution-wait 30 --json
python3 scripts/mlx-agent serve profile list --json
python3 scripts/mlx-agent serve start --path /absolute/strata/profile --runtime strata --jit --profile shared --json
```

Launch uses the usual preview and confirmation. Explicit launch options override
saved settings. Use `serve profile show shared`, `save shared --replace` with the
updated values, or `delete shared` to manage them. Saved changes apply to future
launches; use `serve policy` to change a running endpoint's memory budget.
Restart the endpoint with the selected profile to change Splash startup limits.
For an idle Splash JIT endpoint, `serve stop --if-idle --port <port>
--expected-pid <gateway-pid> --expected-start <process-start>` closes request
admission only when the exact gateway has no active work. If it is busy or does
not support this control, it remains running.
Add `--no-unload-under-pressure` when saving a profile that uses `--keep-loaded`.
Each launch still checks available memory; a saved profile does not reserve RAM.

Change the budget on the same endpoint using its gateway PID:

```bash
python3 scripts/mlx-agent serve policy --port 8080 --expected-pid <gateway-pid> --memory-budget-gb 48 --min-headroom-gb 32 --unload-under-pressure --json
```

Active requests finish before a budget change unloads the worker. New requests
receive `model_reconfiguring` until it unloads; the next request loads the new
allocation. Loading or unloading workers reject budget changes with `model_busy`.
Status exposes the requested `memory_allocation` and `memory_budget_pending`.
Omitting the budget in a later policy update preserves it; `serve policy
--clear-memory-budget` explicitly returns to the original allocation settings.
A budget defaults to
a 2 GB reserve when no headroom is supplied and cannot be combined with an
explicit expert-memory limit at startup. These allocation settings require Strata JIT; typed task routes use the option
as a per-job ceiling instead.

### Idle and pressure controls

Include policy flags in the initial JIT preview and confirmation:

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --idle-timeout 600 --min-headroom-gb 2 --json
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime mlx_lm --jit --idle-timeout 600 --min-headroom-gb 2 --confirm --preview-hash <hash> --json
```

Use the gateway PID from status to replace idle and pressure controls without restarting:

```bash
python3 scripts/mlx-agent serve policy --port 8080 --expected-pid <gateway-pid> --idle-timeout 600 --min-headroom-gb 2 --json
python3 scripts/mlx-agent serve policy --port 8080 --expected-pid <gateway-pid> --idle-timeout 600 --keep-loaded --min-headroom-gb 2 --json
```

Idle time starts after the last request or stream finishes. `--idle-timeout 0`
disables automatic idle unload. `--keep-loaded` prevents automatic idle unload;
it does not preload weights, and manual unload remains available. Omitting
`--keep-loaded` in a policy replacement allows configured idle unloading; omitting
`--min-headroom-gb` disables admission checking when no model budget is active,
and omitting `--context-tokens`
removes the KV cache term. Policy is persisted atomically
in private gateway configuration. Start without policy flags retains manual
unload behavior. Policy flags require JIT.

Add `--unload-under-pressure` with `--min-headroom-gb` to protect the reserve
after loading. New requests return `insufficient_headroom` when OS headroom is
below the reserve; an idle worker unloads while its endpoint stays reachable.
Active requests and streams finish before automatic reclamation. Unknown
headroom returns `memory_unknown` for new requests and does not trigger pressure
unloading.
This option cannot be combined with `--keep-loaded`.

The loaded-request check counts only the reserve. Status records the latest
observation in `resident_memory_check` and any refusal in
`request_blocked_reason`. The cold-load estimate below still applies after
reclamation. Omitting `--unload-under-pressure` in a policy replacement disables
both the loaded-request guard and pressure unloading.

Before a guarded cold load, fresh OS headroom must cover estimated local weight
bytes × (1 + weight overhead), a runtime allowance, and the requested reserve in
decimal GB. These are policy settings, accepted by `serve start`, `serve policy`
and `serve profile save`; omitted settings use the defaults below, and a policy
replacement that omits one returns it to its default.

| Option | Default | Meaning |
| --- | --- | --- |
| `--weight-overhead` | `0.10` | Fraction (0–1) added to weight bytes |
| `--runtime-allowance-gb` | `1.5`; Strata `5` | Runtime workspace (0–1024 GB) |
| `--admission-basis` | `limit` | With a runtime memory limit such as `--splash-max-memory-gb`: `limit` reserves the limit; `estimate` reserves the weight estimate, bounded by the limit |
| `--available-pages` | `free,inactive` | macOS `vm_stat` page classes counted as available, from `free`, `inactive` and `speculative`; Linux uses `MemAvailable` |

```bash
python3 scripts/mlx-agent serve policy --port 8080 --expected-pid <gateway-pid> --idle-timeout 0 --unload-under-pressure --min-headroom-gb 16 --admission-basis estimate --json
```

With `--admission-basis estimate`, growth above the estimate is bounded by the
runtime's own memory limit and protected after loading by
`--unload-under-pressure`.

Add `--context-tokens N` (1024–1048576, with `--min-headroom-gb`) to also cover
the KV cache for N tokens: 2 × layers × KV heads × head dimension × 2 bytes per
token, read from the local `config.json` or its `text_config`. The estimate
assumes every layer keeps a full-attention cache; models with sliding-window or
linear-attention layers need less. A configuration without these values returns
`memory_unknown`. Strata endpoints refuse the option because their estimate
already includes the cache at `--strata-context-tokens`.

Unknown headroom or weight size returns HTTP 503 `memory_unknown`; insufficient
space returns HTTP 503 `insufficient_headroom`. The endpoint remains reachable.
Status includes policy, the dated estimate in `memory_check`, and
`load_blocked_reason`.

Endpoints coordinate pending loads and configured workspace allowances through
a shared memory registry. Other applications and growth beyond the configured
estimates can still change usage. See
[Troubleshooting](../guides/troubleshooting.md).

## Adapters and launchd

`--adapter-path` serves a local LoRA with `mlx_lm`. Default ports are 8080
for `mlx_lm` and 8083 for `mlx-vlm`.

`--thinking off` asks the chat template to skip reasoning: `mlx_lm` receives
`--chat-template-args {"enable_thinking":false}`, and the reviewed plan records
`thinking: off`. Templates without that switch ignore it. Runtimes whose recipe
has no such argument record `thinking: unsupported` and start unchanged.

`--runtime auto` reads local `config.json` and selects a declared MLX-LM or
MLX-VLM loader. Optional backends use their isolated executable, bound into
the eager or JIT preview, rather than global PATH. Specialized preconverted
packs use declared backend adapters without importing runtime code from the
model repository. Review the resolved runtime and executable before confirmation.

`serve start --launchd` installs a receipt-owned plist under a managed
`com.mlx-agent.serve.<port>` label. Review and confirm its plan, then run the
printed `launchctl bootstrap` command yourself. JIT does not support direct
`--launchd`; supervise the gateway through an existing process manager instead.

## API key authentication

Use `serve key create` for a new key or `serve key inspect` for an existing
file. To bring an existing key from a credential manager into a new file,
pipe it to `serve key import` on standard input. For an existing service,
provide its reviewed SHA-256 digest to guard against importing the wrong key.

```bash
mlx-agent serve key import --api-key-file "$key_file" --expected-sha256 "$digest" --json < "$private_source"
mlx-agent serve key inspect --api-key-file "$key_file" --expected-sha256 "$digest" --json
```

Creation and import write a new owner-only file with mode `0600` and refuse
to replace any entry. Import requires redirected or piped input. All three
commands return only the file path and `api_key_sha256` in their result data.
An optional frontend can use this digest for its launch request. Clients still
need the original key to authenticate. A digest cannot recover the secret.

To rotate, create a separate file, review the new route previews, and switch
the routes, front door and clients together. Creating or importing a file
leaves running services unchanged.

Add `--api-key-file /absolute/private/key` to both preview and confirmation
for a supervised loopback endpoint. The file must be an owned regular file
readable only by its owner. Keep it outside the model directory.

Both `--api-key-file` and `--api-key-sha256` require a randomly generated key
of 32–256 characters from `A-Z`, `a-z`, `0-9`, `.`, `_`, `~` and `-`.
If your current key falls outside that format, rotate it before upgrading.
Clients send exactly one of `Authorization: Bearer KEY` or `x-api-key: KEY`.
Never put the key in URLs or command arguments.

Select one credential source per launch. Plans, receipts and process
arguments can contain the digest or file reference. Keep the raw key private.
Authentication requires JIT for chat runtimes and is also available for typed
model endpoints. Omitting it preserves existing local access.

The gateway authenticates model discovery, chat, Messages, Responses, stored
responses, typed jobs, cancellation, results and artifacts before inference.
Missing, wrong or ambiguous credentials receive HTTP 401. The small
`GET /health` response remains available without a key. Host and Origin checks
also apply. Control uses a separate generated credential; an inference key
cannot unload a model or change memory policy.

The reviewed plan binds the credential digest and authentication source.
Startup rechecks both; changed inputs require a fresh preview. File credentials
are rechecked on requests. Stop and review a new key to revoke the previous one.
A key authorizes its holder; it does not identify an executable or provide a
process allowlist.

Plain MLX-LM workers use an inherited Unix listener with a separate private key.
That path accepts fixed-model text chat within a 1 MiB request limit. Vision,
Strata and accelerated chat workers use a loopback port authenticated with a
separate private key. A public endpoint key cannot access these workers.
Typed models run through the supervised resident-task transport and open no
private inference HTTP port. Existing servers retain their configured access
controls until explicitly changed.

For a supervisor such as Secure Agent, `mlx-agent serve private-worker`
accepts `--model` and an inherited `--socket-fd` instead of opening a public
listener. `--describe` reports its protocol without importing MLX or starting
a model. The supervisor owns lifecycle and socket cleanup. This path requires
an installed MLX-LM virtual environment and existing local weights; it never
downloads models or installs a runtime. The Unix directory controls access
by user and does not isolate other processes already running as that user.

## Foreground protected service

Existing service managers can run an authenticated gateway in the foreground:

```sh
mlx-agent serve protected-service --model /absolute/local/model --port 8080 --api-key-file /absolute/private/model.key
```

The key must be an owned, owner-only file. Weights must already exist locally.
The gateway uses a private Unix worker, refuses unrelated browser Host/Origin
headers and checks credentials before inference. SIGTERM closes its worker and
private temporary state. The existing service manager owns restart and stop;
this command does not create a launchd job or a serve receipt. Retire any old
raw model listener before claiming backend isolation. `--describe` reports the
`protected-service-v1` capability and source identity without loading a model.
## Typed model endpoints

For a supported local non-chat model, preview with `--runtime auto` or `tasks`.
For backends that use `/v1/models` for readiness, the server must return a model
list with an identifier before startup succeeds. An empty HTTP response leaves
the endpoint unready. Check the server log if startup times out.

The selected backend must already be installed. The endpoint binds one local
model and advertises its supported `task_kinds` at `GET /v1/models`. It never
executes code from a model repository or downloads weights.

```bash
python3 scripts/mlx-agent serve start --path /absolute/local/model --runtime auto --release-after-request --port 8085 --json
```

Confirm with the same arguments and the returned preview hash. Use
`--keep-loaded --no-release-after-request` to retain the loaded model between
jobs instead. The default for typed endpoints releases weights after each job.
By default, a job that cannot acquire host compute fails with `compute_busy`
while an exclusive operation such as conversion or training owns the host, and
a job whose estimate does not fit fails with a memory admission error; any
retained idle model stays loaded for retry. Set `--execution-wait 30` to
wait up to 30 seconds instead. Cancelling a waiting job preserves its idle model.
`serve policy` can change either mode on an owned endpoint. Manual `serve unload`
releases idle weights without closing its port; active jobs must finish or be
cancelled first. Status reports residency, worker PID, active jobs and memory policy.
Headroom admission and optional idle/pressure handling use the same controls as
chat JIT endpoints. Task routes also accept the per-job cap described above.
Text KV estimates and Strata allocation budgets apply to their own runtimes.

JIT and typed task endpoints coordinate estimated memory admission on the host.
Pending loads and task workspace share the largest headroom reserve configured
by their registered endpoints. Allocated resident weights are already reflected
in OS headroom and are not deducted again. Coding workers reserve runtime and
configured KV/expert-cache growth allowances while serving requests. They
release those reservations when idle. Task workers release workspace after
job completion.
These admission estimates are not OS-enforced process memory limits.

Status includes `memory_reservation` with the endpoint allocation and a shared
registry snapshot from its latest admission or completion. Typed workers also
report timestamped, versioned `worker_memory` load and
cache-hit counts, load time, and MLX active, cache and peak bytes. Unavailable
allocator measurements are `null`. Cold coding allocations remain reserved
until inference output is observed; HTTP readiness alone does not release them.

When a warm chat worker needs its workspace again, the gateway checks the
shared budget and restores the reservation under one lock. Concurrent requests
share that workspace. If the budget is exhausted or the registry is busy,
the request returns HTTP 503 and the previous reservation stays intact.

Submit `POST /v1/tasks` with `{"kind":"...","parameters":{...}}`, using a kind
advertised by that endpoint and the parameters in the [task contract](tasks.md).
The endpoint binds the model path. One job runs at a time and up to 32 more
wait by default. A full queue returns HTTP 429 with `Retry-After`. Accepted
jobs have private durable input snapshots and validated, hashed results.

Submission and status responses take one queue reading for the JSON body
and HTTP headers. The first waiting job has position 1. Position 0 means
the job is outside the waiting queue. The body reports estimated wait in
seconds and `X-MLX-Estimated-Wait-Ms` reports the same estimate in milliseconds.

Read `GET /v1/tasks/ID` and `GET /v1/tasks/ID/result`; cancel with
`POST /v1/tasks/ID/cancel` and `{}`. Download generated WAV, PNG, MP4 or GLB files
from `GET /v1/tasks/ID/artifacts/output`. The complete result JSON is available
at `GET /v1/tasks/ID/artifacts/result`, including results too large to return
inline. The server retains accepted jobs if the client disconnects. Endpoint
interruption is recorded as interrupted when its job is next inspected.

For an active serving workflow, `serve workflow stage --name NAME --role ROLE`
estimates the selected roles using the current shared memory registry. Repeat
`--role` to assess concurrent work. `serve workflow handoff --name NAME --role ROLE
--task-id ID` reads an existing successful typed task and its verified result;
add `--out PATH` to download its output artifact to a new file. Neither command
submits a task or changes the gateway's admission policy.

An endpoint that advertises `embedding` also answers OpenAI
`POST /v1/embeddings` with `{"model":"...","input":...}`. `model` is the `id`
from `GET /v1/models` or the model directory name, as a gateway accepts, and is
echoed in the response; `input` is one string or a list of strings. Token
arrays and `input_type` are refused. `encoding_format` is `float` (default) or
`base64` little-endian float32. `dimensions`, when sent, must equal the model's
native width. Inputs run as embedding jobs of up to 128 texts with a maximum
length of 8192 tokens, and the response returns once every job has finished.
Embedding requests queue behind each other; a request made while a
`/v1/tasks` job runs is refused with `model_busy`. The response has no `usage`.

An endpoint that advertises `classification` also answers TypeSafe System One
`POST /v1/systemone` with `{"model":"...","state":...,"questions":{...}}`, the
same `model` names as embeddings. Each question has a `type` of `noul`,
`choice` or `score`, `instructions` and, except for `noul`, `criteria`. The
request runs as one classification job and returns `model`, `answers`,
`usage` and `latency_ms`. Other fields are refused.

Typed endpoint history lives in `.mlx-agent-receipts/tasks/PORT` under the chosen
`--receipts-dir`. CLI inspection uses that exact path as `task --state-dir`.
These endpoints do not implement chat completions, Messages or Responses.
Embedding endpoints also serve `POST /v1/embeddings`, and classification
endpoints `POST /v1/systemone`.


### Shared execution admission

Resident coding, vision and typed-model endpoints coordinate host execution
ownership with other guarded model operations. Idle endpoints retain their weights without
holding execution ownership. Requests to one text backend can use its native
batching. Served text routes, capped and uncapped task routes, idle unloads and
allocator cache maintenance hold shared execution; memory admission decides
whether another model runs beside them. Another model waits or receives HTTP 503
`compute_busy` only while an exclusive operation, such as conversion, training
or a model without a weight estimate, owns the host.

`--execution-wait` accepts 0–3600 seconds and defaults to 0. It is available on
`serve start`, `serve policy` and saved profiles. Waiting requests count toward
the endpoint request limit. Disconnecting while waiting cancels admission before
loading. A disconnected active request retains ownership while its upstream reply
drains; a reply that cannot drain within 30 seconds stops the owned backend before
releasing execution. Automatic idle and pressure unloads defer while another
model owns execution. This is bounded waiting, without FIFO ordering or preemption.

Common profiles work with coding, vision, classification and generation endpoints.
Profiles containing Strata context or decoding settings require Strata. A budget
without those settings can also cap typed task jobs.
Explicit launch flags override saved values. For retained typed models, include
`--keep-loaded --no-release-after-request --no-unload-under-pressure` when saving
the profile. Status reports active and waiting text requests in `execution`.


### Allocator cache controls

Resident task workers support a cap on free MLX allocator buffers and automatic
reclamation while retaining loaded weights. These settings cover supported task
backends, including classification, audio and 3D generation. They are separate
from model, expert, KV and denoiser caches; they do not impose a process RAM limit.

| Policy field | Values | Behavior |
| --- | --- | --- |
| `allocator_cache_limit_mib` | `null` or integer 0–1048576 | Cap free allocator buffers in MiB; 0 disables caching; null restores the worker's original limit. |
| `cache_reclaim` | `off`, `idle`, `pressure` | Keep the allocator cache, clear it after completed work, or clear it while idle below the headroom reserve or before retrying a refused admission. Default: off. |

Both settings are optional. Pressure reclamation requires
`minimum_headroom_gb` and works with `keep_loaded`: it clears free buffers while
preserving active model tensors. On a qualifying admission refusal, the worker can
reclaim once and retry the same budget and headroom checks. A smaller cache can
require more allocations on the next request. Existing behavior is preserved when these settings are absent.

```bash
python3 scripts/mlx-agent serve start --path /absolute/task/model --runtime tasks --keep-loaded --no-release-after-request --allocator-cache-limit-mib 1024 --cache-reclaim idle --json
python3 scripts/mlx-agent serve policy --port 8085 --expected-pid <gateway-pid> --keep-loaded --no-release-after-request --no-unload-under-pressure --min-headroom-gb 24 --cache-reclaim pressure --json
python3 scripts/mlx-agent serve reclaim-cache --port 8085 --expected-pid <gateway-pid> --json
```

With pressure reclaim and pressure unloading enabled, an idle worker uses
the same headroom reading for both decisions while cache is available.
Low headroom triggers cache reclaim first. Idle deadlines and budget changes
still apply.

Use `--clear-allocator-cache-limit` to restore the worker's original limit.
The cache flags also work with `serve profile save`; explicit launch flags override
saved values. A profile that retains weights should use `--keep-loaded
--no-release-after-request --no-unload-under-pressure`.

Workbench and other clients can inspect `allocator_cache` in endpoint/service
status. `supported`, `policy_fields`, `reclaim_modes` and `control_path` describe
the interface. `available` is null until the worker reports runtime capability.
`configured_policy`, `applied_policy` and `pending` distinguish saved settings
from settings applied by the worker. `active` identifies a control operation;
`last_reclaim` reports the reason, cached bytes before/after, released cached bytes
and timestamp. Allocator measurements do not guarantee equivalent OS headroom.

Apply settings through the protected `POST /_mlx/policy`, for example:

```json
{"allocator_cache_limit_mib":1024,"cache_reclaim":"pressure","minimum_headroom_gb":24}
```

`POST /_mlx/cache` with an empty JSON object reclaims an idle loaded worker's
free buffers immediately. It requires the endpoint control token. Active jobs
return `model_busy`; an exclusive host owner returns `compute_busy`. Automatic maintenance
defers during contention. Saved changes during a job apply at its next safe
boundary. Reclamation never starts an unloaded model.

Chat runtimes advertise `supported: false` for these controls and reject active
allocator settings. Their existing context and Strata expert-memory controls
remain available through their own policies.

## Share over Tailscale

Share a managed JIT chat endpoint with an API key on macOS using Tailscale
1.104.2 or later. Connect Tailscale with MagicDNS and HTTPS enabled, then
choose a free HTTPS port. Tailnet policy controls which devices can reach
that port. Client requests also require the endpoint's existing API key.

```bash
mlx-agent serve tailnet start --port 8080 --https-port 8443
mlx-agent serve tailnet status --json
mlx-agent serve tailnet stop --json
```

The start command shows the API base URL and model ID for review. In scripts,
use `start --json` to preview, then repeat with `--confirm` and the reviewed
`--preview-hash`. Sharing ends when that process exits or you run `stop`. The
local endpoint stays running. The shared API supports model listing and chat
completions, including streaming, with one remote generation at a time.
