# Pi

Pi loads MLX Agent as a model provider. Install from a checkout with Python
3.11 or later and Pi 1.8.0 or later.

```bash
python3 scripts/mlx-agent install pi --scope user --dry-run --json
python3 scripts/mlx-agent install pi --scope user --confirm --preview-hash <preview-hash> --json
python3 scripts/mlx-agent doctor pi --scope user --json
python3 scripts/mlx-agent update pi --scope user --dry-run --json
python3 scripts/mlx-agent uninstall pi --scope user --dry-run --json
```

Review the preview hash before confirming each change. User installs go to
`~/.pi/agent/extensions/mlx-agent`. Set `PI_CODING_AGENT_DIR` to the agent directory
if you use a custom Pi profile, including one you select with `pi --agent-dir`.
For project installs, pass `--scope project --project /absolute/project/path`
to install into `<project>/.pi/extensions/mlx-agent`. Start Pi from that project
and approve its project resources.

With an MLX Agent chat endpoint running, select an `mlx-agent` model in Pi's
`/model` menu. Run `/reload` after starting or changing a served endpoint, or
list the current models from a fresh process with `pi --list-models mlx-agent`.
The provider works with `pi --no-skills`.

To select a shared authenticated front door, set `MLX_AGENT_FRONT_DOOR_URL` to
its loopback `/v1` URL and pass its key in `MLX_AGENT_FRONT_DOOR_KEY`. The
extension reads the same chat routes as the other MLX Agent model adapters.
