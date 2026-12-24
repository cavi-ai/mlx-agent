# Agy

Agy needs a complete plugin directory. From the checkout, assemble the skills
and runtime in an empty directory before installing.

```bash
package="$(mktemp -d)"
python3 scripts/generate_adapters.py --provider agy --package-dir "$package"
agy plugin validate --strict "$package"
agy plugin install "$package"
agy plugin list
```

The package exposes the `mlx-scout skill`, `mlx-adopt skill`, `mlx-wire skill`,
`mlx-bench skill`, `mlx-doctor skill`, `mlx-watch skill`, `mlx-fleet skill`, and
`mlx-task skill`.
Use `/skills` in an Agy session to inspect the loaded skills, then ask Agy to use
the named skill. Agy does not document `/mlx-*` custom slash commands for
plugin skills, so this package does not claim them.

For receipt-owned, reviewable installs, use the universal installer:

```bash
python3 scripts/mlx-agent install agy --scope user --dry-run --json
python3 scripts/mlx-agent install agy --scope user --confirm --preview-hash <preview-hash> --json
python3 scripts/mlx-agent update agy --scope user --dry-run --json
python3 scripts/mlx-agent uninstall agy --scope user --dry-run --json
python3 scripts/mlx-agent doctor agy --scope user --json
```

The user package root is `~/.gemini/config/plugins/mlx-agent`; the project
package root is `<project>/.agents/plugins/mlx-agent`. Validate the generated
package before installation, and use the preview hash before any installer
mutation.
