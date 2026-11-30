# Shared helpers for reading invokes2.db (see _ex6/provider_util.py). Read-only.
# Every script takes an optional SQL WHERE filter on `invokes`, eg: "provider='openai' and ts > '2026-11-20'"
import json, os, re, sqlite3, sys, zlib
from pathlib import Path

base = Path(os.environ.get("APPDATA", Path.home())) if sys.platform == "win32" else Path.home()
DB_PATH = os.environ.get("EX6_INVOKES_DB") or base / "ex6" / "provider_util" / "invokes2.db"
db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def where(argv_i=1):
    return sys.argv[argv_i] if len(sys.argv) > argv_i else "1"


def blob(h):
    return json.loads(zlib.decompress(db.execute("SELECT data FROM blobs WHERE hash=?", (h,)).fetchone()[0]))


def text(x):
    """Flatten any provider content format to plain text."""
    if isinstance(x, str): return x
    if isinstance(x, list): return "\n".join(t for t in map(text, x) if t)
    if isinstance(x, dict):
        for k in ("text", "content", "output"):
            if k in x: return text(x[k])
        if x.get("type") in ("tool_use", "function_call") or "tool_calls" in x: return ""
        if "image_url" in x or x.get("type") == "image": return "<image>"
    return ""


def role(m):
    """system/user/assistant/tool for any provider message format."""
    if m.get("type") == "function_call": return "assistant"
    if m.get("type") == "function_call_output" or m.get("role") == "tool": return "tool"
    if isinstance(m.get("content"), list) and any(b.get("type") == "tool_result" for b in m["content"] if isinstance(b, dict)):
        return "tool"
    return m.get("role") or m.get("type") or "?"


def tool_results(m):
    """[(call_id, text)] for tool results inside one message."""
    if m.get("type") == "function_call_output": return [(m["call_id"], text(m["output"]))]
    if m.get("role") == "tool": return [(m.get("tool_call_id") or m.get("tool_use_id"), text(m["content"]))]
    if isinstance(m.get("content"), list):
        return [(b["tool_use_id"], text(b.get("content"))) for b in m["content"]
                if isinstance(b, dict) and b.get("type") == "tool_result"]
    return []


def invokes(w="1", cols="*"):
    db.row_factory = sqlite3.Row
    rows = db.execute(f"SELECT {cols} FROM invokes WHERE {w} ORDER BY id").fetchall()
    db.row_factory = None
    return rows


def results_by_call_id(w="1"):
    """call_id -> result text, decoding each referenced message blob once."""
    hashes = [h for (h,) in db.execute(
        f"SELECT DISTINCT value FROM (SELECT messages FROM invokes WHERE {w}) i, json_each(i.messages)")]
    out = {}
    for h in hashes:
        m = blob(h)
        if isinstance(m, dict):
            out.update(tool_results(m))
    return out


def calls(w="1"):
    """All tool calls in invoke order: dicts with invoke row fields + name, args, result (None if never seen)."""
    results = results_by_call_id(w)
    out = []
    for r in invokes(w, "id, ts, cwd, ctx, ctx_id, model, provider, output"):
        for i, c in enumerate(json.loads(r["output"] or "{}").get("tool_calls") or []):
            out.append(dict(invoke=r["id"], ts=r["ts"], cwd=r["cwd"], ctx=r["ctx"], ctx_id=r["ctx_id"],
                            model=r["model"], i=i, id=c["id"], name=c["name"], args=c.get("args"),
                            result=results.get(c["id"])))
    return out


def is_error(result):
    return bool(result) and (result.startswith("ERROR") or result.startswith("[exit code"))


def shape(s, n=100):
    """Error message with paths/numbers/quoted bits stripped, for grouping."""
    s = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", s.splitlines()[0] if s else "")
    return re.sub(r"\d+", "N", s)[:n]


def short(s, n=300):
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False)
    s = s.replace("\n", "⏎ ")
    return s if len(s) <= n else s[:n] + f"…(+{len(s) - n})"
