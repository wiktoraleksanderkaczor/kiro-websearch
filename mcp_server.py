#!/usr/bin/env python3
"""
kiro-websearch — self-contained FastMCP stdio server for Kiro web tools.

Tools: web_search, jina_read, web_answer, file_answer.

Setup:
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    .venv/bin/python mcp_server.py     # first run opens browser for SSO

On first run (or when credentials are missing/expired) the server runs the AWS
SSO OIDC device-authorization flow inline: a browser opens; click Allow; tokens
are saved to ~/.config/kiro-mcp/credentials.json. Subsequent runs just refresh.

Re-login: delete ~/.config/kiro-mcp/credentials.json and run again.

Optional env: KIRO_API_REGION, JINA_API_KEY, WEB_ANSWER_MODEL,
KIRO_MCP_CREDS_FILE (override default credentials path), AWS_REGION.
"""
from __future__ import annotations

import asyncio, glob as _glob, json, os, random, string, subprocess, sys
import time, traceback, webbrowser
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
import httpx
from anthropic import APIError, APIStatusError, AsyncAnthropicBedrock
from botocore.exceptions import ClientError
from fastmcp import Context, FastMCP
from fastmcp.tools.tool import ToolResult
from loguru import logger

try:
    from dotenv import load_dotenv; load_dotenv()
except ImportError:
    pass

# Logs to stderr only — stdout is MCP framing.
logger.remove()
logger.add(sys.stderr, level=os.environ.get("KIRO_MCP_LOG_LEVEL", "INFO"))


# ============================================================================
# Config
# ============================================================================

CLAUDE_MODEL = os.getenv("WEB_ANSWER_MODEL", "global.anthropic.claude-opus-4-7")
CLAUDE_TIMEOUT = float(os.getenv("WEB_ANSWER_CLAUDE_TIMEOUT", "300"))
CLAUDE_MAX_TOKENS = int(os.getenv("WEB_ANSWER_MAX_TOKENS", "8192"))
SUMMARIZE_SINGLE_BUDGET = int(os.getenv("WEB_ANSWER_SUMMARIZE_SINGLE_TOKEN_BUDGET", "120000"))
SUMMARIZE_CHUNK_BUDGET = int(os.getenv("WEB_ANSWER_SUMMARIZE_CHUNK_TOKEN_BUDGET", "30000"))
FILE_MAX_BYTES = int(os.getenv("WEB_ANSWER_FILE_MAX_BYTES", str(50 * 1024 * 1024)))
PICKER_MAX_CANDIDATES = int(os.getenv("WEB_ANSWER_PICKER_MAX_CANDIDATES", "2000"))
TOKEN_REFRESH_THRESHOLD = 600  # seconds before expiry to refresh
JINA_RATE_LIMIT, JINA_WINDOW = 20, 60.0  # Jina free tier: 20 req/min/IP

# AWS SSO OIDC config — wire shape mirrors amazon-q-developer-cli exactly.
OIDC_START_URL = os.getenv("KIRO_OIDC_START_URL", "https://view.awsapps.com/start")
OIDC_REGION = "us-east-1"
OIDC_CLIENT_NAME = "Amazon Q Developer for command line"
OIDC_CLIENT_TYPE = "public"
OIDC_SCOPES = ["codewhisperer:completions",
               "codewhisperer:analysis",
               "codewhisperer:conversations"]
OIDC_GRANT_DEVICE = "urn:ietf:params:oauth:grant-type:device_code"

CREDS_PATH = Path(os.getenv("KIRO_MCP_CREDS_FILE")
                  or Path.home() / ".config" / "kiro-mcp" / "credentials.json").expanduser()
Q_HOST = f"https://q.{os.getenv('KIRO_API_REGION', OIDC_REGION)}.amazonaws.com"


# ============================================================================
# Auth: AWS SSO OIDC via boto3 (device-code flow + refresh)
# ============================================================================

class KiroAuth:
    """OIDC token lifecycle: load from disk → refresh under lock → save back.
    On first run (or if the saved client secret has expired), runs the full
    device-authorization flow inline and persists the result."""

    def __init__(self) -> None:
        self._oidc = boto3.client("sso-oidc", region_name=OIDC_REGION)
        self._lock = asyncio.Lock()
        self.access_token: str | None = None
        self.refresh_token: str | None = None
        self.expires_at: datetime | None = None
        self.client_id: str | None = None
        self.client_secret: str | None = None
        self.client_secret_expires_at: int = 0
        self._load()

    def _load(self) -> None:
        if not CREDS_PATH.exists():
            return
        try:
            d = json.loads(CREDS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            return logger.warning(f"creds load failed: {e}")
        self.access_token = d.get("accessToken")
        self.refresh_token = d.get("refreshToken")
        self.client_id = d.get("clientId")
        self.client_secret = d.get("clientSecret")
        self.client_secret_expires_at = d.get("clientSecretExpiresAt", 0)
        if exp := d.get("expiresAt"):
            try:
                self.expires_at = datetime.fromisoformat(exp.replace("Z", "+00:00"))
            except ValueError:
                pass
        logger.info(f"loaded credentials: {CREDS_PATH}")

    def _save(self) -> None:
        CREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        CREDS_PATH.write_text(json.dumps({
            "accessToken": self.access_token,
            "refreshToken": self.refresh_token,
            "expiresAt": self.expires_at.isoformat() if self.expires_at else None,
            "clientId": self.client_id,
            "clientSecret": self.client_secret,
            "clientSecretExpiresAt": self.client_secret_expires_at,
            "startUrl": OIDC_START_URL,
            "region": OIDC_REGION,
            "scopes": OIDC_SCOPES,
        }, indent=2), encoding="utf-8")
        try:
            CREDS_PATH.chmod(0o600)
        except OSError:
            pass

    def _needs_refresh(self) -> bool:
        return not self.expires_at or self.expires_at.timestamp() <= time.time() + TOKEN_REFRESH_THRESHOLD

    def _client_secret_expired(self) -> bool:
        # If we don't know the secret expiry, assume valid until refresh fails.
        return bool(self.client_secret_expires_at) and time.time() >= self.client_secret_expires_at

    async def get(self) -> str:
        async with self._lock:
            if self.access_token and not self._needs_refresh():
                return self.access_token
            try:
                await asyncio.to_thread(self._refresh_or_login)
            except Exception:
                # If refresh failed but we still have a usable cached token, fall back.
                if self.access_token and self.expires_at and datetime.now(timezone.utc) < self.expires_at:
                    logger.warning("refresh failed; using cached token until expiry")
                    return self.access_token
                raise
            if not self.access_token:
                raise RuntimeError("failed to obtain access token")
            return self.access_token

    def _refresh_or_login(self) -> None:
        # No client at all, or secret expired → full device-flow login.
        if not (self.client_id and self.client_secret) or self._client_secret_expired():
            self._device_login()
            return
        # We have a client and refresh_token → just refresh.
        if self.refresh_token:
            try:
                tok = self._oidc.create_token(
                    clientId=self.client_id,
                    clientSecret=self.client_secret,
                    grantType="refresh_token",
                    refreshToken=self.refresh_token,
                )
                self._apply_token(tok)
                self._save()
                return
            except ClientError as e:
                logger.warning(f"refresh failed ({e.response.get('Error', {}).get('Code')}); "
                               "falling back to device login")
        # Otherwise: re-do device flow (refresh_token missing or unrecoverable).
        self._device_login()

    def _device_login(self) -> None:
        logger.info(f"starting device-authorization login (start_url={OIDC_START_URL})")
        reg = self._oidc.register_client(
            clientName=OIDC_CLIENT_NAME,
            clientType=OIDC_CLIENT_TYPE,
            scopes=OIDC_SCOPES,
        )
        self.client_id = reg["clientId"]
        self.client_secret = reg["clientSecret"]
        self.client_secret_expires_at = reg["clientSecretExpiresAt"]

        dev = self._oidc.start_device_authorization(
            clientId=self.client_id,
            clientSecret=self.client_secret,
            startUrl=OIDC_START_URL,
        )
        verification = dev["verificationUriComplete"]
        print(f"\n  >>> Opening browser for AWS SSO approval.\n"
              f"  >>> If it doesn't open, visit:\n      {verification}\n",
              file=sys.stderr)
        try:
            webbrowser.open(verification)
        except Exception:
            pass

        deadline = time.time() + dev["expiresIn"]
        interval = dev["interval"]
        while time.time() < deadline:
            try:
                tok = self._oidc.create_token(
                    clientId=self.client_id,
                    clientSecret=self.client_secret,
                    grantType=OIDC_GRANT_DEVICE,
                    deviceCode=dev["deviceCode"],
                )
                self._apply_token(tok)
                self._save()
                logger.info("device-authorization login complete")
                return
            except self._oidc.exceptions.AuthorizationPendingException:
                time.sleep(interval)
            except self._oidc.exceptions.SlowDownException:
                interval += 5
                time.sleep(interval)
            except self._oidc.exceptions.ExpiredTokenException:
                raise RuntimeError("device code expired without approval")
        raise RuntimeError("device code expired without approval")

    def _apply_token(self, tok: dict) -> None:
        self.access_token = tok["accessToken"]
        if rt := tok.get("refreshToken"):
            self.refresh_token = rt
        # 60s buffer: refresh before the wire actually expires.
        self.expires_at = datetime.now(timezone.utc) + timedelta(seconds=tok["expiresIn"] - 60)
        logger.info(f"token applied; expires {self.expires_at.isoformat()}")


_auth = KiroAuth()
# Validate credentials end-to-end before exposing the MCP server.
try:
    asyncio.run(_auth.get())
except Exception as e:
    sys.exit(f"[fatal] credential bootstrap failed: {e!r}")

_bedrock = AsyncAnthropicBedrock(aws_region=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))


# ============================================================================
# Kiro web_search via MCP
# ============================================================================

def _rand(n: int) -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=n))


async def _kiro_search(query: str) -> dict | None:
    body = {"id": f"web_search_tooluse_{_rand(22)}_{int(time.time()*1000)}_{_rand(8)}",
            "jsonrpc": "2.0", "method": "tools/call",
            "params": {"name": "web_search", "arguments": {"query": query}}}
    try:
        token = await _auth.get()
        async with httpx.AsyncClient(timeout=60.0) as c:
            r = await c.post(f"{Q_HOST}/mcp", json=body, headers={
                "Authorization": f"Bearer {token}",
                "x-amzn-codewhisperer-optout": "false",
                "Content-Type": "application/json"})
        if r.status_code != 200:
            logger.error(f"kiro mcp http {r.status_code}: {r.text[:300]}")
            return None
        env = r.json()
        if env.get("error"):
            logger.error(f"kiro mcp error: {env['error']}")
            return None
        # result.content[0].text is a JSON STRING, not a dict.
        return json.loads(env.get("result", {}).get("content", [{}])[0].get("text", "{}"))
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        logger.error(f"kiro mcp call failed: {e!r}")
        return None


def _format_summary(query: str, results: dict) -> str:
    out = [f'\n<web_search>\nSearch results for "{query}":\n']
    for i, r in enumerate(results.get("results", []), 1):
        out.append(f"\n{i}. Title: **{r.get('title', 'Untitled')}**")
        if ts := r.get("publishedDate"):
            try:
                out.append(f"   Published: {datetime.fromtimestamp(ts/1000):%d %b %Y %H:%M:%S}")
            except (ValueError, OSError):
                pass
        if url := r.get("url"):
            out.append(f"   URL: {url}")
        if snip := r.get("snippet"):
            out.append(f"   {snip}")
    if not results.get("results"):
        out.append("\nNo results found.")
    out.append("\n</web_search>\n")
    return "\n".join(out)


# ============================================================================
# Jina Reader (URL → Markdown)
# ============================================================================

_jina_calls: deque[float] = deque()
_jina_lock = asyncio.Lock()
_JINA_HINTS = {403: "blocked/paywalled", 404: "not found",
               405: "legal/geo-block", 429: "rate limited; wait ~60s or set JINA_API_KEY"}


async def _jina_fetch(url: str) -> tuple[bool, str]:
    url = (url or "").strip()
    if not url:
        return False, "`url` is required."
    if not url.startswith(("http://", "https://")):
        return False, f"`url` must be http(s)://, got {url!r}."

    # Rate limit: rolling 60s window.
    async with _jina_lock:
        while True:
            now = time.monotonic()
            while _jina_calls and now - _jina_calls[0] >= JINA_WINDOW:
                _jina_calls.popleft()
            if len(_jina_calls) < JINA_RATE_LIMIT:
                _jina_calls.append(now)
                break
            await asyncio.sleep(JINA_WINDOW - (now - _jina_calls[0]) + 0.05)

    headers = {"Accept": "text/plain"}
    if k := os.getenv("JINA_API_KEY"):
        headers["Authorization"] = f"Bearer {k}"
    try:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as c:
            r = await c.get(f"https://r.jina.ai/{url}", headers=headers)
    except httpx.TimeoutException:
        return False, f"Jina timed out fetching {url}."
    except httpx.HTTPError as e:
        return False, f"Jina request failed: {e!r}"

    if r.status_code == 200:
        return True, r.text
    if hint := _JINA_HINTS.get(r.status_code):
        return False, f"Jina HTTP {r.status_code} for {url}: {hint}"
    if r.status_code >= 500:
        return False, f"Jina upstream {r.status_code} for {url}."
    return False, f"Jina HTTP {r.status_code} for {url}: {r.text[:300]}"


# ============================================================================
# Bedrock helper
# ============================================================================

# Anthropic structured-outputs subset rejects minItems/maxItems/etc; enforce ranges via prompt.
def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "additionalProperties": False,
            "required": required or list(props), "properties": props}


_QUERIES_SCHEMA = _schema({"queries": {"type": "array", "items": {"type": "string"}}})
_DECISION_SCHEMA = _schema({
    "sufficient": {"type": "boolean"}, "rationale": {"type": "string"},
    "follow_up_queries": {"type": "array", "items": {"type": "string"}}})
_FILTER_SCHEMA = _schema({"decisions": {"type": "array", "items": _schema({
    "index": {"type": "integer"}, "keep": {"type": "boolean"},
    "reason": {"type": "string"}})}})


async def _claude(prompt: str, *, label: str, schema: dict | None = None) -> Any:
    """Bedrock call. Without schema → text. With schema → forced tool_use → parsed input dict.
    Retries once on transient 5xx (cold-start grammar-compile race)."""
    started = time.monotonic()
    kw: dict[str, Any] = {"model": CLAUDE_MODEL, "max_tokens": CLAUDE_MAX_TOKENS,
                          "messages": [{"role": "user", "content": prompt}]}
    if schema is not None:
        kw["tools"] = [{"name": "respond", "description": "Return the structured response.",
                        "input_schema": schema}]
        kw["tool_choice"] = {"type": "tool", "name": "respond"}

    last: Exception | None = None
    for attempt in (1, 2):
        try:
            msg = await asyncio.wait_for(_bedrock.messages.create(**kw), timeout=CLAUDE_TIMEOUT)
        except asyncio.TimeoutError:
            raise RuntimeError(f"{label}: Bedrock timed out after {CLAUDE_TIMEOUT}s")
        except APIStatusError as e:
            last = e
            if attempt == 1 and 500 <= e.status_code < 600:
                logger.warning(f"{label}: transient {e.status_code}, retrying")
                continue
            body = e.response.text if e.response is not None else "<no body>"
            raise RuntimeError(f"{label}: Bedrock {e.status_code}: {body}") from e
        except APIError as e:
            last = e
            if attempt == 1:
                logger.warning(f"{label}: transient {e!r}, retrying")
                continue
            raise RuntimeError(f"{label}: Bedrock error: {e}") from e

        logger.info(f"{label}: ok in {time.monotonic()-started:.1f}s "
                    f"(in={msg.usage.input_tokens} out={msg.usage.output_tokens})")
        if schema is not None:
            tool = next((b for b in msg.content if getattr(b, "type", None) == "tool_use"), None)
            if tool is None:
                raise RuntimeError(f"{label}: no tool_use block (stop={msg.stop_reason!r})")
            return tool.input
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
        if not text:
            raise RuntimeError(f"{label}: no text content")
        return text
    raise RuntimeError(f"{label}: failed after retry ({last!r})")


# ============================================================================
# Summarization (single-shot or map-reduce)
# ============================================================================

def _est_tokens(text: str) -> int:
    return len(text) // 3  # 3 chars/token: conservative upper bound for English


def _chunk(text: str, char_budget: int) -> list[str]:
    if len(text) <= char_budget:
        return [text]
    out, pos = [], 0
    while pos < len(text):
        end = min(pos + char_budget, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", " "):
                idx = text.rfind(sep, pos + int(char_budget * 0.9), end)
                if idx > pos:
                    end = idx + len(sep); break
        out.append(text[pos:end]); pos = end
    return out


_SUMMARIZE_RULES = (
    "Write 3-12 faithful bullets covering ONLY parts relevant to the question(s). "
    "Quote short phrases for precision. If the page doesn't address it, say so in "
    "one line. No speculation, no preamble.")


async def _summarize(questions: str, query: str, url: str, body: str) -> str:
    """One source → bullet summary. Map-reduce if oversized; one synthesis pass."""
    ctx = f"Question(s):\n{questions}\n\nSearch query: {query}\nURL: {url}"
    if _est_tokens(body) <= SUMMARIZE_SINGLE_BUDGET:
        return await _claude(
            f"Extract research notes from this page. {_SUMMARIZE_RULES}\n\n{ctx}\n\n"
            f"<page>\n{body}\n</page>", label=f"summarize[{url}]")

    chunks = _chunk(body, SUMMARIZE_CHUNK_BUDGET * 3)
    logger.info(f"summarize[{url}]: oversized → map-reduce / {len(chunks)} chunks")

    async def _one(i: int, c: str) -> str:
        return await _claude(
            f"CHUNK {i+1}/{len(chunks)} of one page (in order). A later pass merges. "
            f"{_SUMMARIZE_RULES}\n\n{ctx} (chunk {i+1}/{len(chunks)})\n\n"
            f"<chunk>\n{c}\n</chunk>", label=f"summarize[{url}]#c{i+1}")

    summaries = await asyncio.gather(*(_one(i, c) for i, c in enumerate(chunks)),
                                      return_exceptions=True)
    good = [f"### Chunk {i+1}/{len(chunks)}\n{s}" for i, s in enumerate(summaries)
            if not isinstance(s, BaseException)]
    if not good:
        raise RuntimeError(f"summarize[{url}]: every chunk failed")
    return await _claude(
        f"Merge chunk-level summaries into one coherent page summary. De-duplicate, "
        f"resolve contradictions by quoting the more authoritative chunk, drop tangents. "
        f"{_SUMMARIZE_RULES}\n\n{ctx}\n\nChunk summaries:\n" + "\n\n".join(good),
        label=f"summarize[{url}]#synth")


# ============================================================================
# web_answer: plan → search → filter → fetch+summarize → decide → loop
# ============================================================================

def _format_questions(q: str | list[str]) -> str:
    if isinstance(q, str):
        return q.strip()
    return "\n".join(f"- {x.strip()}" for x in q if x and x.strip())


async def _plan(questions: str, history: list[str] | None = None) -> list[str]:
    hist = ("\n\nQueries already executed (do NOT repeat or paraphrase):\n"
            + "\n".join(f"- {q}" for q in history)) if history else ""
    data = await _claude(
        "You are a research planner. Produce distinct, high-signal web search queries "
        "covering the question(s) from complementary angles.\n\n"
        "REQUIREMENTS:\n"
        "- MULTIPLE queries (3+ for narrow, 6-10 for broad/multi-part).\n"
        "- Different angles per query (definition, mechanics, history, comparison, "
        "criticism, performance, production usage, edge cases).\n"
        "- Specific, under 200 chars, likely to surface authoritative primary sources.\n"
        "- Multi-part questions: every part covered by at least one query.\n\n"
        f"Question(s):\n{questions}{hist}\n\nReturn JSON matching the schema.",
        label="plan", schema=_QUERIES_SCHEMA)
    seen, out = set(), []
    for q in data.get("queries", []):
        q = q.strip()
        if q and q.lower() not in seen:
            seen.add(q.lower()); out.append(q)
    return out


async def _filter(questions: str, query: str, candidates: list[dict]) -> list[dict]:
    """Triage URLs by relevance before fetching. Fail-open."""
    if not candidates:
        return []
    listing = "\n".join(
        f"[{i}] title: {(c.get('title') or '').strip()!r}\n"
        f"    url: {(c.get('url') or '').strip()}\n"
        f"    snippet: {(c.get('snippet') or '').strip()!r}"
        for i, c in enumerate(candidates))
    try:
        data = await _claude(
            "Filter web search results for relevance before we fetch them.\n\n"
            "KEEP: primary sources (official docs, vendor pages, READMEs, papers, RFCs); "
            "reputable secondary (expert blogs, GitHub, Wikipedia, SO); directly on-topic.\n"
            "DROP: SEO listicles, off-topic keyword overlap, marketing with no substance, "
            "scrape mirrors, paywalled when better alternatives exist.\n"
            "When in doubt, KEEP.\n\n"
            f"Question(s):\n{questions}\n\nSearch query: {query}\n\nCandidates:\n{listing}\n\n"
            "Return one decision per candidate by `index`, covering every index once.",
            label=f"filter[{query[:40]}]", schema=_FILTER_SCHEMA)
    except Exception as e:
        logger.warning(f"filter failed for {query!r}; keeping all. {e!r}")
        return list(candidates)

    keep, seen = set(), set()
    for d in data.get("decisions", []) or []:
        try:
            idx = int(d.get("index"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(candidates) and idx not in seen:
            seen.add(idx)
            if d.get("keep"):
                keep.add(idx)
    keep |= set(range(len(candidates))) - seen  # missing → keep
    return [c for i, c in enumerate(candidates) if i in keep]


async def _fetch_and_summarize(questions: str, query: str, url: str) -> dict | None:
    ok, body = await _jina_fetch(url)
    if not ok:
        logger.info(f"fetch fail {url}: {body}")
        return None
    try:
        return {"query": query, "url": url,
                "summary": await _summarize(questions, query, url, body)}
    except Exception as e:
        logger.warning(f"summarize raised for {url}: {e!r}")
        return None


async def _query_pipeline(questions: str, query: str,
                          seen: set[str], lock: asyncio.Lock) -> list[dict]:
    """search → dedup → filter → fetch+summarize, fully pipelined per URL."""
    if len(query) > 200:
        logger.warning(f"dropping over-length query: {query!r}")
        return []
    results = await _kiro_search(query)
    if not results or "results" not in results:
        return []
    async with lock:
        candidates = []
        for r in results["results"]:
            u = (r.get("url") or "").strip()
            if u and u not in seen:
                seen.add(u); candidates.append(r)
    if not candidates:
        return []
    kept = await _filter(questions, query, candidates)
    if not kept:
        return []
    fetched = await asyncio.gather(
        *(_fetch_and_summarize(questions, query, (r.get("url") or "").strip())
          for r in kept if (r.get("url") or "").strip()),
        return_exceptions=True)
    return [n for n in fetched if isinstance(n, dict)]


def _format_notes(notes: list[dict], header: str = "Note") -> str:
    return "\n\n".join(
        f"### {header} {i+1}\nQuery: {n['query']}\nURL: {n['url']}\nSummary:\n{n['summary']}"
        for i, n in enumerate(notes))


async def _decide(questions: str, notes: list[dict]) -> dict:
    return await _claude(
        "Evaluate whether these notes are sufficient to fully answer the question(s). "
        "Be strict: if any sub-question is unaddressed or weakly supported, set "
        "sufficient=false and propose 3-7 specific follow-up queries (under 200 chars, "
        f"non-overlapping with prior).\n\nQuestion(s):\n{questions}\n\n"
        f"Notes:\n{_format_notes(notes)}\n\nReturn JSON.",
        label="decide", schema=_DECISION_SCHEMA)


async def _final_answer(questions: str, notes: list[dict]) -> str:
    return await _claude(
        "Write a thorough, well-structured answer using ONLY the research notes below. "
        "Cite sources inline by URL in parentheses. If notes contradict, surface the "
        "disagreement. If notes don't cover something the question asks, say so.\n\n"
        f"Question(s):\n{questions}\n\nResearch notes:\n{_format_notes(notes, 'Source')}"
        f"\n\nAnswer:", label="final_answer")


# ============================================================================
# file_answer: glob expansion + git ignore + LLM picker + summarize
# ============================================================================

def _read_text(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"not a regular file: {path}")
    if path.stat().st_size > FILE_MAX_BYTES:
        raise ValueError(f"file too large: {path.stat().st_size} > {FILE_MAX_BYTES} cap")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"file not UTF-8 ({e.reason} at byte {e.start})") from e


def _is_text(path: Path) -> bool:
    """4 KB sniff: NUL byte → binary, otherwise UTF-8 decodable → text."""
    try:
        with path.open("rb") as f:
            chunk = f.read(4096)
    except OSError:
        return False
    if not chunk:
        return True
    if b"\x00" in chunk:
        return False
    try:
        chunk.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def _git_ignored_subset(paths: list[Path]) -> set[Path]:
    """Return the subset of paths git would ignore. Groups by repo; one
    `git check-ignore --stdin` call per repo. Paths outside any repo are kept."""
    if not paths:
        return set()
    # Group by enclosing git root.
    by_root: dict[Path, list[Path]] = {}
    for p in paths:
        cur = p.parent
        for c in (cur, *cur.parents):
            if (c / ".git").exists():
                by_root.setdefault(c, []).append(p)
                break
    ignored: set[Path] = set()
    for root, group in by_root.items():
        try:
            r = subprocess.run(
                ["git", "-C", str(root), "check-ignore", "--stdin", "--no-index"],
                input="\n".join(str(p) for p in group),
                capture_output=True, text=True, timeout=10)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            logger.warning(f"git check-ignore failed at {root}: {e}")
            continue
        # exit 0 = some ignored, 1 = none ignored, >1 = error
        if r.returncode > 1:
            logger.warning(f"git check-ignore error at {root}: {r.stderr.strip()}")
            continue
        ignored.update(Path(line) for line in r.stdout.splitlines() if line)
    return ignored


def _expand_paths(paths: str | list[str], *, respect_git: bool) -> tuple[list[Path], bool]:
    """Expand to absolute file paths. Plain file passes through, plain directory walked
    one level (no recursion), glob uses recursive=True. Globs filtered by gitignore (if
    respect_git) and a content-based text/binary sniff. Relative paths rejected."""
    if isinstance(paths, str):
        paths = [paths]
    out: list[Path] = []
    seen: set[Path] = set()
    used_glob = False
    glob_matches: list[Path] = []  # collected for bulk gitignore check

    for raw in paths:
        s = (raw or "").strip()
        if not s:
            continue
        if not s.startswith(("/", "~")):
            raise ValueError(f"path must be absolute or `~`-anchored, got {s!r}")
        expanded = os.path.expanduser(s)
        if any(c in expanded for c in "*?["):
            used_glob = True
            for m in sorted(_glob.glob(expanded, recursive=True)):
                p = Path(m)
                if p.is_file() and p not in seen:
                    glob_matches.append(p)
                    seen.add(p)
            continue
        path = Path(expanded).resolve()
        if path.is_dir():
            for ch in sorted(path.iterdir()):
                if ch.is_file() and ch not in seen:
                    seen.add(ch); out.append(ch)
        elif path.is_file():
            if path not in seen:
                seen.add(path); out.append(path)
        else:
            out.append(path)  # non-existent: surface clear error per-file later

    if glob_matches:
        ignored = _git_ignored_subset(glob_matches) if respect_git else set()
        for p in glob_matches:
            if p in ignored or not _is_text(p):
                continue
            out.append(p)
    return out, used_glob


async def _pick_files(questions: str, candidates: list[Path]) -> list[Path]:
    """LLM picker for glob expansions. Returns a subset relevant to the question(s).
    Truncates absurdly large candidate sets so the listing fits in one prompt."""
    if len(candidates) > PICKER_MAX_CANDIDATES:
        logger.warning(f"pick: truncating {len(candidates)} → {PICKER_MAX_CANDIDATES}; "
                       "narrow your glob for full coverage")
        candidates = candidates[:PICKER_MAX_CANDIDATES]
    by_ext: dict[str, list[Path]] = {}
    for p in candidates:
        by_ext.setdefault(p.suffix.lower() or "<no-ext>", []).append(p)
    extensions = sorted(by_ext)
    paths_str = [str(p) for p in candidates]
    listing = "\n".join(
        f"\n## {ext}  ({len(by_ext[ext])} files)\n" + "\n".join(f"  {p}" for p in by_ext[ext])
        for ext in extensions)

    schema = _schema({
        "include_extensions": {"type": "array", "items": {"type": "string", "enum": extensions},
            "description": "Whole extensions to include. '<no-ext>' for files without one."},
        "include_paths": {"type": "array", "items": {"type": "string", "enum": paths_str},
            "description": "One-off paths in addition to extension picks."},
        "rationale": {"type": "string"}})
    r = await _claude(
        "Pick which local files to read for the question(s). A glob produced many "
        f"candidates; select a subset.\n\n## Question(s)\n{questions}\n\n"
        f"## Candidate files ({len(candidates)} grouped by extension){listing}\n\n"
        "Pick by extension when a whole category clearly applies, by path for one-offs, "
        "or both. Empty lists if nothing relevant — explain in rationale.",
        label="pick", schema=schema)
    exts = set(r.get("include_extensions") or [])
    picks = set(r.get("include_paths") or [])
    selected = [p for p in candidates
                if (p.suffix.lower() or "<no-ext>") in exts or str(p) in picks]
    if not selected:
        raise RuntimeError(
            f"selector chose zero files. Rationale: {r.get('rationale') or '(none)'}")
    return selected


# ============================================================================
# Progress notifications
# ============================================================================

def _make_progress(ctx: Context | None):
    """Return an async `prog(msg)` that auto-increments step and emits to all
    available channels (report_progress + ctx.info + stderr log)."""
    step = 0

    async def prog(msg: str) -> None:
        nonlocal step
        step += 1
        logger.info(f"progress {step}: {msg}")
        if ctx is None:
            return
        for fn in (lambda: ctx.report_progress(progress=step, total=None, message=msg),
                   lambda: ctx.info(msg)):
            try:
                await fn()
            except Exception as e:
                logger.debug(f"progress channel failed: {e}")
    return prog


# ============================================================================
# MCP tools
# ============================================================================

mcp = FastMCP("kiro-websearch")


@mcp.tool
async def web_search(query: str) -> ToolResult:
    """Run ONE Kiro web search. Returns up to 10 raw results (title, URL, date,
    full snippet) wrapped in `<web_search>...</web_search>`.

    Use for raw hits to inspect/browse. Do NOT use for research questions
    (use `web_answer`) or when you already have a URL (use `jina_read`).

    Args:
        query: Search-engine-style query, NOT a question. Specific keywords
            beat full sentences. Max 200 chars.
    """
    query = (query or "").strip()
    if not query:
        return ToolResult(content="`query` is required.")
    if len(query) > 200:
        return ToolResult(content=f"`query` exceeds 200-char limit ({len(query)} chars).")
    logger.info(f"web_search: {query!r}")
    results = await _kiro_search(query)
    if results is None:
        return ToolResult(content="Web search failed. Upstream Kiro MCP returned no result.")
    return ToolResult(content=_format_summary(query, results))


@mcp.tool
async def jina_read(url: str) -> ToolResult:
    """Fetch ONE URL via r.jina.ai → clean Markdown (HTML stripped).

    Use for a specific URL to read in full. Do NOT use without a URL
    (use `web_search` first) or for research questions (use `web_answer`).

    Returns body on success or short error string (403/404/405/429/5xx/timeout).

    Args:
        url: Absolute http:// or https:// URL.
    """
    _ok, body = await _jina_fetch(url)
    return ToolResult(content=body)


@mcp.tool
async def web_answer(questions: str | list[str], answer_mode: str = "answer",
                     ctx: Context | None = None) -> ToolResult:
    """End-to-end web research: plan multi-angle queries → search → filter SEO/
    off-topic → read survivors → summarize → synthesize cited answer. Loops
    with follow-ups until coverage is sufficient.

    Prefer over chaining `web_search` + `jina_read` (more angles, parallel,
    relevance-filtered). Do NOT use for one specific URL, raw hits, or when
    the answer is already in your context.

    Args:
        questions: ONE question OR list of related sub-questions. Lists work
            better for multi-part questions.
        answer_mode: "answer" → synthesized prose with citations; "notes" →
            per-source bullet-summaries grouped by query.
    """
    if answer_mode not in ("answer", "notes"):
        return ToolResult(content=f"answer_mode must be 'answer' or 'notes', got {answer_mode!r}.")
    qtext = _format_questions(questions)
    if not qtext:
        return ToolResult(content="`questions` is required and must be non-empty.")

    started = time.monotonic()
    all_notes: list[dict] = []
    history: list[str] = []
    seen_urls: set[str] = set()
    seen_lock = asyncio.Lock()
    iteration = 0
    prog = _make_progress(ctx)

    try:
        await prog("Planning initial search queries...")
        queries = await _plan(qtext)
        if not queries:
            return ToolResult(content="Failed to plan any search queries.")

        while True:
            iteration += 1
            history.extend(queries)
            await prog(f"Iter {iteration}: {len(queries)} pipelines (search→filter→fetch+summarize)...")
            iter_results = await asyncio.gather(
                *(_query_pipeline(qtext, q, seen_urls, seen_lock) for q in queries),
                return_exceptions=True)
            iter_notes = []
            for r in iter_results:
                if isinstance(r, BaseException):
                    logger.warning(f"pipeline raised: {r!r}")
                else:
                    iter_notes.extend(r)
            all_notes.extend(iter_notes)
            logger.info(f"iter {iteration}: +{len(iter_notes)} (total={len(all_notes)})")

            if not iter_notes:
                if not all_notes:
                    return ToolResult(content="Web research produced no usable results. Try rephrasing.")
                logger.warning("no new notes; rendering with existing")
                break

            await prog(f"Iter {iteration}: deciding sufficiency over {len(all_notes)} sources...")
            decision = await _decide(qtext, all_notes)
            if decision.get("sufficient"):
                logger.info(f"sufficient: {decision.get('rationale', '')}")
                break
            prior = {h.lower() for h in history}
            follow_ups = [q.strip() for q in (decision.get("follow_up_queries") or [])
                          if q and q.strip() and q.strip().lower() not in prior]
            if not follow_ups:
                logger.warning("decider says insufficient but no novel follow-ups; stopping")
                break
            queries = follow_ups

        await prog(f"Synthesizing final {answer_mode} from {len(all_notes)} sources...")
        if answer_mode == "notes":
            by_q: dict[str, list[dict]] = {}
            for n in all_notes:
                by_q.setdefault(n["query"], []).append(n)
            parts = [f"# Research notes for: {qtext}\n",
                     f"_{len(all_notes)} sources across {len(by_q)} queries_\n"]
            for q, ns in by_q.items():
                parts.append(f"\n## Query: {q}\n")
                parts.extend(f"### {n['url']}\n{n['summary']}\n" for n in ns)
            content = "\n".join(parts)
        else:
            content = await _final_answer(qtext, all_notes)
        logger.info(f"web_answer: done in {time.monotonic()-started:.1f}s "
                    f"({iteration} iter, {len(all_notes)} notes)")
        return ToolResult(content=content)

    except Exception as e:
        logger.error(f"web_answer failed: {e!r}\n{traceback.format_exc()}")
        return ToolResult(content=(
            f"web_answer failed: `{e.__class__.__name__}`: {e}\n\n"
            f"Progress: {iteration} iter, {len(history)} queries, "
            f"{len(seen_urls)} URLs, {len(all_notes)} summaries."))


@mcp.tool
async def file_answer(questions: str | list[str], files: str | list[str],
                      answer_mode: str = "answer", respect_git: bool = True,
                      ctx: Context | None = None) -> ToolResult:
    """Answer question(s) using local text files. Reads each, summarizes
    against the question, synthesizes a cited answer. Handles arbitrarily
    large files (map-reduce).

    Use for synthesized answers across many or large files. Do NOT use for ONE
    small file (use `Read`), when you need verbatim contents (returns summaries),
    or for web sources (use `web_answer`).

    Args:
        questions: ONE question OR list of related sub-questions.
        files: One path or list. Each entry: file, directory (one-level walk,
            NOT recursive), or glob (`~/repo/**/*.py`). `*?[` triggers glob;
            `**` is recursive. Paths MUST be absolute or `~`-anchored. Glob
            matches filtered by gitignore (if respect_git=True) and a content
            text/binary sniff. Multi-file globs go through an LLM picker.
        answer_mode: "answer" → synthesized prose; "notes" → per-file
            bullet-summaries verbatim.
        respect_git: When True, apply enclosing repo's gitignore to glob matches.
    """
    if answer_mode not in ("answer", "notes"):
        return ToolResult(content=f"answer_mode must be 'answer' or 'notes', got {answer_mode!r}.")
    qtext = _format_questions(questions)
    if not qtext:
        return ToolResult(content="`questions` is required and must be non-empty.")
    if not files or (isinstance(files, list) and not any(p and p.strip() for p in files)):
        return ToolResult(content="`files` is required and must be non-empty.")

    try:
        expanded, used_glob = _expand_paths(files, respect_git=respect_git)
    except ValueError as e:
        return ToolResult(content=f"Invalid path: {e}")
    if not expanded:
        return ToolResult(content=(
            "`files` expanded to zero paths. If you used a glob, every match was "
            "gitignored or non-text. Try `respect_git=False` or supply explicit paths."))
    if used_glob and len(expanded) > 1:
        try:
            expanded = await _pick_files(qtext, expanded)
        except RuntimeError as e:
            return ToolResult(content=str(e))

    started = time.monotonic()
    logger.info(f"file_answer: mode={answer_mode} files={len(expanded)}")
    prog = _make_progress(ctx)

    async def _summarize_file(p: Path) -> dict | None:
        label = str(p)
        try:
            content = await asyncio.to_thread(_read_text, p)
        except ValueError as e:
            logger.warning(f"file load failed [{label}]: {e}")
            return None
        try:
            return {"query": f"file:{label}", "url": label,
                    "summary": await _summarize(qtext, f"file:{label}", label, content)}
        except Exception as e:
            logger.warning(f"file summarize failed [{label}]: {e!r}")
            return None

    try:
        await prog(f"Loading and summarizing {len(expanded)} files in parallel...")
        results = await asyncio.gather(
            *(_summarize_file(p) for p in expanded), return_exceptions=True)
        all_notes = [r for r in results if isinstance(r, dict)]
        if not all_notes:
            return ToolResult(content=(
                "No usable file summaries. Check paths and that files are UTF-8 text "
                "under the size cap."))

        await prog(f"Deciding whether {len(all_notes)} files are sufficient...")
        decision = await _decide(qtext, all_notes)
        sufficient = bool(decision.get("sufficient"))
        rationale = decision.get("rationale", "")

        await prog(f"Synthesizing final {answer_mode} from {len(all_notes)} files...")
        if answer_mode == "notes":
            parts = [f"# File-grounded notes for: {qtext}\n",
                     f"_{len(all_notes)} files summarized_\n"]
            if not sufficient:
                parts.append(f"\n> **Decider note** (corpus is fixed): {rationale}\n")
            parts.extend(f"\n## {n['url']}\n{n['summary']}\n" for n in all_notes)
            content = "\n".join(parts)
        else:
            content = await _final_answer(qtext, all_notes)
            if not sufficient:
                content += (f"\n\n---\n_Note: decider flagged that the provided files "
                            f"may not fully cover the question(s) ({rationale!s}). The "
                            "answer above is grounded only in the supplied files._")
        logger.info(f"file_answer: done in {time.monotonic()-started:.1f}s "
                    f"({len(all_notes)} notes)")
        return ToolResult(content=content)

    except Exception as e:
        logger.error(f"file_answer failed: {e!r}\n{traceback.format_exc()}")
        return ToolResult(content=(
            f"file_answer failed: `{e.__class__.__name__}`: {e}\n\n"
            f"Files attempted: {len(expanded)}."))


if __name__ == "__main__":
    mcp.run()
