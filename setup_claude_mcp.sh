#!/usr/bin/env bash
# Register the kiro-websearch MCP server with Claude Code (user-scope: global
# across all your projects). Run once per machine.
#
# Usage:   ./setup_claude_mcp.sh
# Reset:   claude mcp remove kiro-websearch -s user
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${REPO_DIR}/.venv"
VENV_PY="${VENV_DIR}/bin/python"

# 1. Ensure venv exists with required deps.
if [[ ! -x "${VENV_PY}" ]]; then
  echo "==> creating venv at ${VENV_DIR}"
  python3 -m venv "${VENV_DIR}"
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install -r "${REPO_DIR}/requirements.txt"
fi

# 2. Verify claude CLI is on PATH.
if ! command -v claude >/dev/null 2>&1; then
  echo "error: \`claude\` CLI not found on PATH" >&2
  echo "       install Claude Code first: https://docs.claude.com/en/docs/claude-code" >&2
  exit 1
fi

# 3. Remove any prior registration so re-runs are idempotent.
claude mcp remove kiro-websearch -s user >/dev/null 2>&1 || true

# 4. Register. -s user = global (lives in ~/.claude.json user section).
claude mcp add kiro-websearch -s user -- "${VENV_PY}" "${REPO_DIR}/mcp_server.py"

echo
echo "==> registered. Verify with:  claude mcp list"
echo "==> first run will open a browser for AWS SSO login."
echo "==> tools exposed: web_search, jina_read, web_answer, file_answer"
