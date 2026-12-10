# SSD-tiered MoE expert streaming

Mixture-of-Experts (MoE) checkpoints store a small set of always-active dense
weights alongside a much larger pool of routed expert weights. When a local
checkpoint exceeds available Unified RAM, `mlx-agent` inspects its exact
byte layout directly from `.safetensors` headers and classifies whether it
fits fully in RAM, qualifies for interactive SSD tiering, or belongs on the
async tasks tier.

## Zero-copy SafeTensors expert indexing

`mlx_agent.ssd_moe_index` parses only the JSON headers of sharded
`.safetensors` files in place without rewriting checkpoints, splitting shards,
or allocating extra disk space (`extra_disk_bytes: 0`).

- **Packed 3D `switch_mlp` tensors** (`[num_experts, out, in]`): indexed via
  axis-0 byte-offset slicing (`base_offset + expert_id * expert_stride_bytes`)
  across `weight`, `scales`, and `biases`.
- **Unpacked per-expert tensors** (`...layers.{L}.mlp.experts.{e}.{proj}.*`):
  indexed directly by tensor file offset and byte length.
- **Path and header validation**: enforces a 100 MiB header ceiling, strict
  file-size bounds, and regular-file checks. Symlinks are rejected by default;
  passing `--allow-hf-cache-symlinks` allows Hugging Face Hub snapshot
  symlinks whose resolved targets stay strictly inside the sibling `blobs/`
  directory.

## Scan-resistant 2Q Unified-RAM caching

Under multi-expert routing (`top-K` bursts), a single-queue LRU cache can
evict hot experts during transient tail-expert scans. The tiered streamer uses
a fixed-budget two-queue (2Q) cache in Unified RAM:

- **Probation FIFO queue**: receives newly loaded experts on first access.
- **Protected LRU queue**: promotes an expert on a second hit so one-off tail
  experts do not displace frequently routed experts.
- **Direct SSD reads**: persistent read-only shard file descriptors (using
  `F_NOCACHE` on macOS when available) with bounded asynchronous `os.pread`
  layer-ahead prefetching avoid polluting the OS page cache.

## Unified-RAM budget and tier policy

Given a usable Unified RAM budget, `mlx-agent` reserves memory for pinned
dense weights, KV cache, and OS/Metal safety headroom:

```text
lru_budget = max(0, usable_ram - pinned_dense - kv_reserve - safety_headroom)
coverage_ratio = lru_budget / expert_pool
```

The minimum active memory is the largest sum of routed expert bytes in any
layer. The planner uses the checkpoint's routing fan-out when available. This
estimates weight capacity. In-flight reads and activations also use memory.

When `--ram-budget-gb` is omitted, `usable_ram` defaults to 75% of detected
host physical RAM (`sysctl -n hw.memsize`). Default reserves are `4.0` GB for
KV cache and `2.0` GB for safety headroom.

| Tier | Condition | Serving guidance |
| --- | --- | --- |
| `resident` | Entire checkpoint (`pinned_dense + expert_pool + reserves`) fits in `usable_ram` (`coverage_ratio == 1.0`). | Serve directly in Unified RAM without SSD expert streaming. |
| `interactive_tiered` | Expert pool exceeds `lru_budget`, `coverage_ratio >= 0.20`, and `lru_budget` holds at least one active token's routed experts. | Suitable for interactive serving with 2Q Unified-RAM caching and SSD prefetch. |
| `async_task_tiered` | Pinned dense weights and at least one active token's experts fit, but `coverage_ratio < 0.20`. | Route to asynchronous or batched task workloads rather than interactive chat. |
| `insufficient_ram` | Pinned dense weights plus reserves exceed `usable_ram`, or `lru_budget` cannot hold one active token's routed experts. | Use a smaller quantization, reduce reserves, or select a host with more RAM. |

## Inspecting a checkpoint

`serve inspect-ssd-moe` reads checkpoint headers and reports a sizing plan.
Applications can use the streaming classes as library components.

```bash
python3 scripts/mlx-agent serve inspect-ssd-moe --path /path/to/model
python3 scripts/mlx-agent serve inspect-ssd-moe --path /path/to/model --ram-budget-gb 24 --kv-reserve-gb 4 --json
python3 scripts/mlx-agent serve inspect-ssd-moe --path /path/to/hf/snapshot --allow-hf-cache-symlinks --json
```

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--path` | Required | Local directory containing `.safetensors` shards. |
| `--ram-budget-gb` | 75% of host RAM | Usable Unified RAM budget in GB (`> 0` and `<= 16384`). |
| `--kv-reserve-gb` | `4.0` | Memory reserved for KV cache in GB (`0` to `16384`). |
| `--safety-headroom-gb` | `2.0` | Memory reserved for OS and Metal headroom in GB (`0` to `16384`). |
| `--allow-hf-cache-symlinks` | Off | Permit snapshot symlinks confined to a Hugging Face Hub sibling `blobs/` directory. |
| `--json` | Off | Emit machine-readable JSON instead of the human summary. |

### Output and exit codes

- Exit code `0`: prints either the human summary or structured JSON containing
  `layout`, `num_layers`, `num_experts_per_layer`, `pinned_dense_gb`,
  `expert_pool_gb`, `lru_budget_gb`, `coverage_ratio`, `tier`, and nested
  `index` and `plan` objects.
- Exit code `1`: returned on invalid budget values or checkpoint indexing errors.
  With `--json`, prints `{"ok": false, "operation": "serve-inspect-ssd-moe", "error": {"code": ..., "message": ...}}`.
- Exit code `2`: returned on command-line syntax errors, such as an omitted
  `--path`. The parser prints usage to standard error.

## Serving with SSD expert tiering

To launch a supervised MLX-LM JIT endpoint with SSD-backed routed expert
streaming, pass `--ssd-moe-expert-memory-gb` (finite float in `0.1`–`4096` GB)
during both preview and confirmation:

```bash
python3 scripts/mlx-agent serve start --path /path/to/model --runtime mlx_lm --jit --ssd-moe-expert-memory-gb 12 --json
python3 scripts/mlx-agent serve start --path /path/to/model --runtime mlx_lm --jit --ssd-moe-expert-memory-gb 12 --confirm --preview-hash <hash> --json
```

### Named profiles and workflow sets

Save `--ssd-moe-expert-memory-gb` in a named serving profile for reuse across
`serve start --profile` and workflow sets:

```bash
python3 scripts/mlx-agent serve profile save moe-tiered --min-headroom-gb 8 --ssd-moe-expert-memory-gb 12 --json
python3 scripts/mlx-agent serve start --path /path/to/model --runtime mlx_lm --jit --profile moe-tiered --json
```

Profiles validate `ssd_moe_expert_memory_gb` as a finite float in `0.1`–`4096` GB,
refuse combining it with Splash or Strata profile settings, and require an
`mlx_lm` runtime when loaded by `serve start --profile` or a workflow member.
Passing `--ssd-moe-expert-memory-gb` explicitly on `serve start` overrides the
saved profile value.

### Validation and memory reservation

- **Runtime and mode**: requires `--runtime mlx_lm` (or `auto` resolving to
  `mlx_lm`) and `--jit`. Refuses conflicting flags (`--adapter-path`,
  `--training-receipt`, `--m5-prefill`, `--prompt-lookup`, `--vision-cache`,
  `--shared-prefix-cache-mib`).
- **Checkpoint checks** include rejection of dense checkpoints (`ssd_moe_not_moe`),
  additive expert projection biases (`ssd_moe_unsupported_checkpoint`), budgets
  classified as `insufficient_ram`, and symlinked shards under `--path`.
  Cached `--repo` launches allow confined
  Hugging Face Hub sibling `blobs/` symlinks and pass
  `--ssd-moe-allow-hf-cache-symlinks` to the worker wrapper.
- **Tiered residency sizing** uses pinned dense weights, the smaller of the
  requested cache budget and total expert pool, and `expert_staging_bytes` for
  raw buffers and MLX weights in a single I/O-sized batch. The worker evaluates
  that batch before reading the next. The plan stores their sum as
  `ssd_moe_profile.estimated_resident_bytes`.
  Cold-load admission adds KV cache and runtime headroom to this estimate.
- **Plan and receipt binding**: `ssd_moe_profile` (including the source
  fingerprint, tier, layout, layer/expert counts, and `adapter_enabled`) is
  bound into the preview hash, worker configuration, serve receipt, and status
  output. Omitting `--ssd-moe-expert-memory-gb` omits `ssd_moe_profile` and
  leaves existing preview hashes unchanged.

See [Serve](../lifecycle/serve.md), [Command line](./cli.md), and [Runtimes](./runtimes.md) for related serving commands.
