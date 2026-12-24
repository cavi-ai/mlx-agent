---
name: "mlx-wire"
description: "Preview and confirm wiring a chosen MLX model."
metadata: { "openclaw": { "requires": { "bins": ["python3"] } } }
---

# MLX Wire

Resolve `<runtime-root>` to the absolute path of `../.mlx-agent` relative to the directory containing this SKILL.md (`{baseDir}` in OpenClaw). Never resolve the bundled executable from the shell working directory.

canonical capability ID: mlx-agent.wire

Use the structured CLI to inspect the target configuration without mutation:

`python3 <runtime-root>/scripts/mlx-agent wire render <model> --target <target> --path <config-path> --json`

Then request the exact transaction diff and preview hash without confirmation. This command is intentionally non-mutating and exits nonzero while it waits for confirmation:

`python3 <runtime-root>/scripts/mlx-agent wire apply <model> --target <target> --path <config-path> --json`

Show that returned diff and preview hash. Do not write configuration files directly. Only after the user explicitly confirms that exact preview, run:

`python3 <runtime-root>/scripts/mlx-agent wire apply <model> --target <target> --path <config-path> --confirm --preview-hash <preview-hash> --json`

Never download model weights without an explicit confirmation. Report the transaction receipt returned by the CLI.
