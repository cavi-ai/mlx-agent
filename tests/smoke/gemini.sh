#!/usr/bin/env bash
# Exercise the installed extension with recorded discovery responses.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${PYTHON:-python3}"
SMOKE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/mlx-agent-gemini-smoke.XXXXXX")"
cleanup() {
  rm -rf "$SMOKE_ROOT"
}
trap cleanup EXIT

export HOME="$SMOKE_ROOT/home"
export XDG_CACHE_HOME="$SMOKE_ROOT/xdg-cache"
export XDG_CONFIG_HOME="$SMOKE_ROOT/xdg-config"
export XDG_STATE_HOME="$SMOKE_ROOT/xdg-state"
unset MLX_AGENT_HOME MLX_AGENT_CONFIG_ROOT
mkdir -p "$HOME"
EXTENSION_ROOT="$HOME/.gemini/extensions/mlx-agent"

USER_PLAN="$("$PYTHON" "$ROOT/scripts/mlx-agent" install gemini --scope user --dry-run --json)"
USER_HASH="$(printf '%s' "$USER_PLAN" | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["data"]["preview"]["preview_hash"])')"
"$PYTHON" "$ROOT/scripts/mlx-agent" install gemini --scope user --confirm --preview-hash "$USER_HASH" --json >/dev/null
test -f "$EXTENSION_ROOT/gemini-extension.json"
test -f "$EXTENSION_ROOT/skills/mlx-scout/SKILL.md"

(
  cd "$SMOKE_ROOT"
  MLX_AGENT_FIXTURE="$ROOT/tests/fixtures/scout_responses.json" \
    "$PYTHON" -I "$EXTENSION_ROOT/scripts/mlx-agent" discover --limit 1 --json
) | "$PYTHON" -I -c '
import json
import sys

result = json.load(sys.stdin)
if result["status"] != "ok" or result["operation"] != "discover":
    sys.exit("Gemini bundle did not return a successful Scout result")
'

USER_REMOVE="$("$PYTHON" "$ROOT/scripts/mlx-agent" uninstall gemini --scope user --dry-run --json)"
USER_REMOVE_HASH="$(printf '%s' "$USER_REMOVE" | "$PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["data"]["preview"]["preview_hash"])')"
"$PYTHON" "$ROOT/scripts/mlx-agent" uninstall gemini --scope user --confirm --preview-hash "$USER_REMOVE_HASH" --json >/dev/null
test ! -e "$EXTENSION_ROOT/gemini-extension.json"
test ! -e "$EXTENSION_ROOT/scripts/mlx-agent"

echo "Gemini extension install, fixture-backed Scout, and uninstall: passed"
