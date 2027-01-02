# /revive: rebuild an agent from the invoke log (provider_util.LOG_INVOKES), to ask it about what it did.
# Not logged, so not restored: image data, reasoning effort, per-context hooks, the last reply's encrypted reasoning.

import functools
import inspect
import json
import os
import sys
import zlib
from typing import Optional
import ex6
from ex6 import Message
from _ex6 import provider_util


def _load(invoke_id):
    db = provider_util._db()
    try:
        row = db.execute("SELECT ctx, cwd, model, messages, tools, output FROM invokes WHERE id = ?", (invoke_id,)).fetchone()
        if not row: return None
        blob = lambda h: json.loads(zlib.decompress(db.execute("SELECT data FROM blobs WHERE hash = ?", (h,)).fetchone()[0]))
        name, cwd, model, hashes, tools, output = row
        return name, cwd, model, [blob(h) for h in json.loads(hashes)], blob(tools), json.loads(output)
    finally:
        db.close()


def _text(content):
    if isinstance(content, dict): content = content["content"]  # MCP tool result
    if isinstance(content, str): return content
    return "\n".join(b["text"] if "text" in b else "[image not logged]" for b in content or [])


def _call(c):
    if "function" in c:  # openrouter
        return {"id": c["id"], "name": c["function"]["name"], "args": json.loads(c["function"]["arguments"] or "{}")}
    return {"id": c["id"], "name": c["name"], "args": c["args"]}


def _from_openai(items, model):
    out = []
    turn = []  # consecutive reasoning/message/function_call items = one assistant message

    def end_turn():
        if not turn: return
        text = "".join(p["text"] for it in turn if it["type"] == "message" for p in it["content"] if p["type"] == "output_text")
        calls = [{"id": it["call_id"], "name": it["name"], "args": json.loads(it["arguments"] or "{}")}
                 for it in turn if it["type"] == "function_call"]
        state = {"provider": "openai", "model": model.split("/", 1)[1], "items": list(turn)}
        out.append(Message("assistant", text, tool_calls=calls, provider_state=state))
        turn.clear()

    for it in items:
        if it["type"] == "function_call_output":
            end_turn()
            out.append(Message("tool", _text(it["output"]), tool_call_id=it["call_id"]))
        elif it["type"] == "message" and it["role"] != "assistant":
            end_turn()
            out.append(Message("system" if it["role"] == "developer" else "user", _text(it["content"])))
        else:
            turn.append(it)
    end_turn()
    return out


def _from_chat(messages, model):
    """anthropic + openrouter logs."""
    out = []
    for m in messages:
        role, content = m["role"], m["content"]
        blocks = content if isinstance(content, list) else []
        if role == "tool":
            out.append(Message("tool", _text(content), tool_call_id=m.get("tool_use_id") or m.get("tool_call_id")))
            continue
        for b in blocks:
            if b["type"] == "tool_result":
                out.append(Message("tool", _text(b["content"]), tool_call_id=b["tool_use_id"]))
        calls = [_call(c) for c in m.get("tool_calls") or []]
        calls += [{"id": b["id"], "name": b["name"], "args": b["input"]} for b in blocks if b["type"] == "tool_use"]
        if blocks:
            content = [b for b in blocks if b["type"] not in ("tool_result", "tool_use")]
            if not content and not calls: continue
        state = None
        if m.get("reasoning_details"):
            state = {"provider": "openrouter", "model": model, "reasoning_details": m["reasoning_details"]}
        out.append(Message(role, _text(content), tool_calls=calls or None, native_calls=m.get("native_calls") or None,
                           provider_state=state))
    return out


def _find_tool(tui, name):
    for ctx in tui.context_list():
        if name in ctx.get_tools(): return ctx.get_tools()[name]
    for mod_name, mod in list(sys.modules.items()):
        fn = getattr(mod, name, None) if mod_name.startswith("_ex6.") else None
        if inspect.isfunction(fn) and next(iter(inspect.signature(fn).parameters), None) == "ctx":
            return fn


def _tool(tui, logged):
    """Today's tool with its logged description. A tool that isn't loaded here keeps its schema, but errors when called."""
    if isinstance(logged, str): return ex6.NativeTool(logged)
    logged = logged.get("function") if isinstance(logged.get("function"), dict) else logged
    if "name" not in logged: return ex6.NativeTool(logged["type"])
    name = logged["name"]
    fn = _find_tool(tui, name)
    if fn:
        @functools.wraps(fn)
        def tool(*args, **kwargs):
            return fn(*args, **kwargs)
    else:
        def tool(ctx, **kwargs):
            raise RuntimeError(f"{name} is not available in this revived session")
        schema = logged.get("inputSchema") or logged["parameters"]
        types = {"integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
        P = inspect.Parameter
        tool.__name__ = name
        tool.__signature__ = inspect.Signature([P("ctx", P.POSITIONAL_OR_KEYWORD)] + [
            P(k, P.KEYWORD_ONLY, annotation=types.get(v.get("type"), str), default=P.empty if k in schema["required"] else None)
            for k, v in schema["properties"].items()])
    tool.get_ex6_description = lambda ctx: logged["description"]
    return tool


def revive_context(tui, invoke_id):
    """Context as it was right after the invoke replied, or None if it isn't in the log."""
    loaded = _load(invoke_id)
    if not loaded or not loaded[3]: return None
    name, cwd, model, logged, tools, output = loaded
    is_openai = "type" in logged[0]
    messages = _from_openai(logged, model) if is_openai else _from_chat(logged, model)
    for m in messages: m.origin = "Unknown"  # only logged for the last prompt
    calls = output["tool_calls"]
    if output["text"] or calls:
        messages.append(Message("assistant", output["text"], tool_calls=calls or None))
    # Every call needs a result, and this reply's results only appear in the next invoke.
    messages += [Message("tool", "[interrupted]", tool_call_id=c["id"]) for c in calls]
    return ex6.Context(tui.app, ex6.unique_name(tui, f"revived_{name}"), model=model,
                       reasoning=tui.current.reasoning if tui.current else "high", messages=messages,
                       tools=[_tool(tui, t) for t in tools], cwd=cwd if os.path.isdir(cwd) else None)


def _recent_lines():
    db = provider_util._db()
    try:
        rows = db.execute("SELECT max(id), ts, cwd, ctx, model FROM (SELECT * FROM invokes ORDER BY id DESC LIMIT 5000) "
                          "WHERE ctx NOT LIKE '\\_\\_%' ESCAPE '\\' GROUP BY ctx_id ORDER BY 1 DESC LIMIT 200").fetchall()
    finally:
        db.close()
    return ["/revive <id>    latest invoke of each recent agent:", ""] + [
        f"{i}  {ts}  {os.path.basename(cwd or '')}/{ctx}  {model}" for i, ts, cwd, ctx, model in rows]


@ex6.command
def revive(tui, invoke_id: Optional[int] = None):
    'Revive an agent from the invoke log, as it was after invoke <id>. No id: list recent.'
    if invoke_id is None:
        ex6.text_panel(tui, _recent_lines())
        return
    ctx = revive_context(tui, invoke_id)
    if not ctx:
        tui.echo(f"no messages logged for invoke {invoke_id}", error=True)
        return
    tui.add_context(ctx)
    tui.current = ctx
    tui.echo(f"revived {invoke_id}, cwd {ctx.cwd or os.getcwd()}")
