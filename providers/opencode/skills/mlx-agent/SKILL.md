---
name: "mlx-agent"
description: "Use when a task involves local MLX models: finding, adopting, wiring, benchmarking, diagnosing, watching, routing or running local inference tasks."
compatibility: opencode
---

# MLX Agent

The MLX model lifecycle is available through these commands. Each runs as the
`mlx-advisor` agent with its own capability skill. Suggest the matching command
instead of running the CLI directly.

- `/mlx-scout`: Discover MLX models suitable for the current host.
- `/mlx-adopt`: Verify and recommend an MLX model for a requested role.
- `/mlx-wire`: Preview and confirm wiring a chosen MLX model.
- `/mlx-bench`: Measure a locally served MLX model without downloading it.
- `/mlx-doctor`: Diagnose local model inventories, wiring drift, and endpoint health.
- `/mlx-watch`: Digest Hugging Face changes for owned models against a stored baseline.
- `/mlx-fleet`: Preview and confirm a one-shot per-role router configuration.
- `/mlx-task`: Run, track and collect durable local inference tasks.
