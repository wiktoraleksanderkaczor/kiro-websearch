# kiro-websearch

A self-contained [FastMCP](https://github.com/jlowin/fastmcp) stdio server that
exposes four web-research tools to any MCP-compatible client (Claude Code,
Claude Desktop, etc.):

| Tool | What it does |
| --- | --- |
| **`web_search`** | One Kiro/Q Developer web search → raw hits (title, URL, date, snippet). |
| **`jina_read`** | Fetch one URL via [r.jina.ai](https://jina.ai/reader/) → clean Markdown. |
| **`web_answer`** | Plan multi-angle queries → search → filter → fetch → summarize → decide → loop → cited answer. |
| **`file_answer`** | Same synthesis pipeline but grounded in local files (globs, gitignore-aware, map-reduce for huge files). |

`web_answer` and `file_answer` use Claude (Opus 4.7 by default) on Amazon Bedrock
for planning, filtering, summarization and final synthesis.

---

## Quick start

```bash
git clone <this-repo> kiro-websearch
cd kiro-websearch
./setup_claude_mcp.sh
```

`setup_claude_mcp.sh` will:

1. Create a `.venv/` and `pip install -r requirements.txt`.
2. Register the server with the `claude` CLI at user scope so it's available
   across every project (`claude mcp list` to verify).

The first tool invocation opens your browser for AWS SSO approval (device-code
flow). Tokens land at `~/.config/kiro-mcp/credentials.json` (mode `0600`) and
refresh automatically.

To re-login: delete that file and call any tool again.

To unregister: `claude mcp remove kiro-websearch -s user`.

---

## Requirements

- **Python 3.10+** (uses PEP 604 unions, `match` is not used).
- **AWS account** with access to Bedrock Claude models in your chosen region
  (default `us-east-1`). The SSO start URL defaults to AWS Builder ID
  (`https://view.awsapps.com/start`) — set `KIRO_OIDC_START_URL` to point at an
  Identity Center / org-specific portal if you have one.
- **`claude` CLI** on `PATH` (only needed for `setup_claude_mcp.sh`; the server
  itself works with any MCP client).

---

## Configuration

All env vars are optional — the defaults work out of the box. Copy `.env.example`
to `.env` and uncomment what you want to change; the server loads `.env` on
startup if `python-dotenv` is installed.

| Var | Default | Purpose |
| --- | --- | --- |
| `AWS_REGION` | `AWS_DEFAULT_REGION` or `us-east-1` | Bedrock region. |
| `WEB_ANSWER_MODEL` | `global.anthropic.claude-opus-4-7` | Bedrock model ID / inference profile. |
| `WEB_ANSWER_CLAUDE_TIMEOUT` | `300` | Per-call Bedrock timeout (seconds). |
| `WEB_ANSWER_MAX_TOKENS` | `8192` | Max output tokens per Bedrock call. |
| `WEB_ANSWER_SUMMARIZE_SINGLE_TOKEN_BUDGET` | `120000` | Summarize-in-one-shot threshold. |
| `WEB_ANSWER_SUMMARIZE_CHUNK_TOKEN_BUDGET` | `30000` | Map-reduce chunk size when over budget. |
| `WEB_ANSWER_FILE_MAX_BYTES` | `52428800` (50 MB) | Hard cap per file for `file_answer`. |
| `WEB_ANSWER_PICKER_MAX_CANDIDATES` | `2000` | Max paths the LLM picker considers. |
| `KIRO_API_REGION` | same as OIDC region | Override the `q.{region}.amazonaws.com` host. |
| `KIRO_OIDC_START_URL` | `https://view.awsapps.com/start` | AWS SSO start URL. |
| `KIRO_MCP_CREDS_FILE` | `~/.config/kiro-mcp/credentials.json` | Token cache path. |
| `KIRO_MCP_LOG_LEVEL` | `INFO` | `TRACE` / `DEBUG` / `INFO` / `WARNING` / `ERROR`. |
| `JINA_API_KEY` | _(unset)_ | Lifts Jina Reader past the 20 req/min/IP free tier. |

---

## Tools

### `web_search(query)`

One Kiro web search. Up to 10 raw results wrapped in `<web_search>...</web_search>`.
Use this for raw hits to inspect or browse — not for "answer this question."

### `jina_read(url)`

Fetch one URL through `r.jina.ai` and return clean Markdown. Built-in rolling
20 req/min rate limit; set `JINA_API_KEY` for more headroom. Returns short
diagnostic strings on `403` / `404` / `405` / `429` / `5xx` / timeout.

### `web_answer(questions, answer_mode="answer")`

End-to-end research loop:

```
plan ─► search ─► filter (LLM, drops SEO/off-topic) ─► fetch (Jina) ─► summarize
                                                                          │
                                                                          ▼
                                                                       decide
                                                                          │
                                                       sufficient? ──N──► follow-ups (loop)
                                                                          │ Y
                                                                          ▼
                                                                final synthesis
```

- `questions`: one question or a list of related sub-questions (lists work
  better for multi-part research).
- `answer_mode`:
  - `"answer"` (default) — synthesized prose with inline URL citations.
  - `"notes"` — per-source bullet summaries grouped by query.
- Every stage runs in parallel where it can; URLs are deduped across iterations.

### `file_answer(questions, files, answer_mode="answer", respect_git=True)`

Same synthesis pipeline, but the corpus is local files instead of the web.

- `files`: a path, directory (one-level walk, **not** recursive), or glob
  (`~/repo/**/*.py`). Must be absolute or `~`-anchored.
- Globs are filtered by the enclosing repo's `.gitignore` (when
  `respect_git=True`) and a 4 KB binary/text content sniff.
- Multi-file globs flow through an LLM picker that selects relevant files by
  extension and one-off paths.
- Files larger than `WEB_ANSWER_SUMMARIZE_SINGLE_TOKEN_BUDGET` are chunked and
  summarized map-reduce style. Hard cap at `WEB_ANSWER_FILE_MAX_BYTES`.

---

## Architecture notes

- **Single file, no DB.** All state is in-process; the only durable file is the
  OIDC credentials cache.
- **Auth.** `KiroAuth` mirrors the wire shape of `amazon-q-developer-cli`:
  `register_client` → `start_device_authorization` → poll `create_token` until
  the user clicks Allow → persist client + token + refresh token. Refreshes are
  serialized through an `asyncio.Lock`; a refresh failure falls back to the
  cached token if it's still valid.
- **Bedrock calls.** Forced tool use is used wherever a structured response is
  needed (planning, filtering, sufficiency decisions, file picking). One
  retry on transient `5xx` (Bedrock cold-start grammar-compile race).
- **Logging.** All logs go to stderr (stdout is reserved for MCP framing). Set
  `KIRO_MCP_LOG_LEVEL=DEBUG` for tool-call traces.
- **Progress.** `web_answer` and `file_answer` emit MCP progress notifications
  at each phase so clients with progress UIs (Claude Code) show a live status.

---

## Development

```bash
# Run the server directly (stdio; bind via your MCP client of choice).
.venv/bin/python mcp_server.py

# Crank up logging.
KIRO_MCP_LOG_LEVEL=DEBUG .venv/bin/python mcp_server.py

# Force a fresh login.
rm ~/.config/kiro-mcp/credentials.json
.venv/bin/python mcp_server.py
```

The whole server lives in `mcp_server.py`; tools register via `@mcp.tool` and
the MCP wiring is `FastMCP("kiro-websearch")` + `mcp.run()` at the bottom.

---

## License

TBD.
