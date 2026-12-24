---
name: "mlx-watch"
description: "Digest Hugging Face changes for owned models against a stored baseline."
metadata: { "openclaw": { "requires": { "bins": ["python3"] } } }
---

# MLX Watch

Resolve `<runtime-root>` to the absolute path of `../.mlx-agent` relative to the directory containing this SKILL.md (`{baseDir}` in OpenClaw). Never resolve the bundled executable from the shell working directory.

canonical capability ID: mlx-agent.watch

Record or compare the owned-model baseline:

`python3 <runtime-root>/scripts/mlx-agent watch snapshot --json`
`python3 <runtime-root>/scripts/mlx-agent watch diff --json`

Present the classified findings as returned. Watch writes only its own state file and never downloads model weights or changes configuration.
