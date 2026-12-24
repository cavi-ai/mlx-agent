---
name: "mlx-bench"
description: "Measure a locally served MLX model without downloading it."
metadata: { "openclaw": { "requires": { "bins": ["python3"] } } }
---

# MLX Bench

Resolve `<runtime-root>` to the absolute path of `../.mlx-agent` relative to the directory containing this SKILL.md (`{baseDir}` in OpenClaw). Never resolve the bundled executable from the shell working directory.

canonical capability ID: mlx-agent.bench

Measure a model already served by a running local runtime:

`python3 <runtime-root>/scripts/mlx-agent bench run --repo <repo> --runtime <runtime> --json`

For a fixed read-file and two-edit correctness workload, use `python3 <runtime-root>/scripts/mlx-agent bench coding --repo <repo> --runtime mlx_lm --json`. Report quality checks and cache provenance with the timings. This synthetic workload does not establish general coding quality or a comparative speed advantage.

Present the returned measurements as returned. Bench must not start servers, download model weights, or change configuration; the model must already be served by an existing local runtime.
