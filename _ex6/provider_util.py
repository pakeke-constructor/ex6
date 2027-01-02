# Shared provider helpers: invoke logging and subscription usage (invokes2.db).

import json
import hashlib
import os
import sqlite3
import time
import uuid
import zlib
from contextlib import suppress
from pathlib import Path
import ex6


def _log_safe(value):
    if isinstance(value, dict) and value.get("type") in ("base64", "image") and "data" in value:  # anthropic / MCP images
        return {**value, "data": "<base64 data omitted>"}
    if isinstance(value, dict):
        return {k: _log_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_log_safe(v) for v in value]
    if isinstance(value, str) and value.startswith("data:") and ";base64," in value:
        return "<base64 data omitted>"
    return value


LOG_INVOKES = False
_DB_PATH = None
_DB_LIMIT = 1_000_000_000  # bytes of live data in invokes2.db; oldest invokes are culled past this


def configure_invoke_logging(enabled: bool, *, path: str | os.PathLike | None = None):
    """Configure process-wide logging without a TUI. Omitted path keeps the current location."""
    global LOG_INVOKES, _DB_PATH
    if path is not None:
        _DB_PATH = Path(path).expanduser().resolve()
    LOG_INVOKES = enabled


def _db():
    path = _DB_PATH if _DB_PATH is not None else ex6.get_folder("provider_util") / "invokes2.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS blobs(hash TEXT PRIMARY KEY, data BLOB);  -- data = zlib(json)
        CREATE TABLE IF NOT EXISTS invokes(id INTEGER PRIMARY KEY, ts, cwd, ctx, ctx_id, model, provider,
            input_tokens, output_tokens, cached_tokens, cache_write_tokens, cost, finish_reason, error,
            duration_ms, messages TEXT, tools TEXT, output TEXT);
        CREATE TABLE IF NOT EXISTS usage(provider, window, used, resets, ts, PRIMARY KEY(provider, window));
    """)
    with suppress(sqlite3.OperationalError):  # column already exists
        db.execute("ALTER TABLE invokes ADD COLUMN origin TEXT NOT NULL DEFAULT 'Unknown'"
                   " CHECK(origin IN ('Human', 'Bot', 'Unknown'))")  # who wrote the last user message. Unknown = logged before this column
    return db


def _blob(db, value):
    data = json.dumps(_log_safe(value), sort_keys=True)
    h = hashlib.sha256(data.encode()).hexdigest()[:16]
    db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?)", (h, zlib.compress(data.encode())))
    return h


def _db_size(db):
    return db.execute("SELECT (page_count - freelist_count) * page_size "
                      "FROM pragma_page_count(), pragma_freelist_count(), pragma_page_size()").fetchone()[0]


def _cull(db):
    """Over the limit: drop oldest invokes and their orphaned blobs until under 90% of it."""
    if _db_size(db) <= _DB_LIMIT:
        return
    while _db_size(db) > _DB_LIMIT * 0.9:
        db.execute("DELETE FROM invokes WHERE id IN "
                   "(SELECT id FROM invokes ORDER BY id LIMIT (SELECT COUNT(*) / 10 + 1 FROM invokes))")
        db.execute("DELETE FROM blobs WHERE hash NOT IN "
                   "(SELECT value FROM invokes, json_each(invokes.messages) UNION SELECT tools FROM invokes)")


def log_invoke(ctx, provider, messages, tools, result, text=""):
    """Record a finished invoke. messages/tools: the provider-format payload actually sent."""
    if not LOG_INVOKES: return
    from datetime import datetime
    output = {"text": text, "tool_calls": result.tool_calls, "native_calls": result.native_calls}
    duration_ms = int((time.time() - ctx.last_invoke_time_start) * 1000) if ctx.last_invoke_time_start else None
    if "provider_util:ctx_id" not in ctx.data:
        ctx.data["provider_util:ctx_id"] = uuid.uuid4().hex
    origin = next((m.origin for m in reversed(ctx.get_messages()) if m.role == "user"), "Unknown")
    db = _db()
    try:
        with db:  # one transaction per invoke
            hashes = [_blob(db, m) for m in messages]
            db.execute(
                "INSERT INTO invokes (ts, cwd, ctx, ctx_id, model, provider, input_tokens, output_tokens, cached_tokens,"
                " cache_write_tokens, cost, finish_reason, error, duration_ms, messages, tools, output, origin)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), ctx.cwd or os.getcwd(), ctx.name,
                 ctx.data["provider_util:ctx_id"], ctx.model, provider, result.input_tokens, result.output_tokens,
                 result.cached_tokens, result.cache_write_tokens, result.cost, result.finish_reason, result.error,
                 duration_ms, json.dumps(hashes), _blob(db, tools or []), json.dumps(_log_safe(output)), origin))
            _cull(db)
    finally:
        db.close()


def record_usage(provider, windows):
    """Save how much of a subscription is used, as reported along with a reply. windows: {"5h": (used %, unix time it resets)}.
    The DB is the SSOT, shared by all ex6 processes and external readers; ts = when it was last reported."""
    db = _db()
    try:
        with db:
            db.executemany("INSERT OR REPLACE INTO usage VALUES (?,?,?,?,?)",
                           [(provider, window, used, resets, time.time()) for window, (used, resets) in windows.items()])
    finally:
        db.close()


_usage_cache = {}  # provider -> (time read, windows); footers read every frame


def get_usage(provider):
    """Last reported usage per window: [{window, used (%), resets, ts}]. Windows that have reset since are left out: their usage is unknown."""
    read_at, windows = _usage_cache.get(provider, (0, []))
    if time.time() - read_at > 3:
        db = _db()
        try:
            rows = db.execute("SELECT window, used, resets, ts FROM usage WHERE provider = ?", (provider,)).fetchall()
        finally:
            db.close()
        windows = [dict(zip(("window", "used", "resets", "ts"), row)) for row in rows]
        _usage_cache[provider] = (time.time(), windows)
    return [w for w in windows if w["resets"] > time.time()]


def _fmt_reset(secs):
    days, remainder = divmod(int(secs), 86400)
    h, m = remainder // 3600, (remainder % 3600) // 60
    if days:
        return f"{days}d {h}h"
    return f"{h}h{m:02d}m" if h else f"{m}m"


def draw_usage(buf, r, provider, theme, bar_color, text_color):
    """Footer: the provider's window that is closest to its limit, right-aligned."""
    x, y, w, h = r
    windows = get_usage(provider)
    if not windows:
        msg = "(unknown usage)"
        buf.puts(x + w - len(msg) - 2, y, msg, txt_color=theme.muted)
        return
    top = max(windows, key=lambda win: win["used"])
    filled = min(10, max(0, round(top["used"] / 10)))
    text = f" {top['used']:.0f}% used / {top['window']}, resets in {_fmt_reset(top['resets'] - time.time())}"
    bx = x + w - (10 + len(text)) - 2
    buf.puts(bx, y, "█" * filled, txt_color=bar_color)
    buf.puts(bx + filled, y, "░" * (10 - filled), txt_color=theme.muted)
    buf.puts(bx + 10, y, text, txt_color=text_color)
