# Dependencies: openai
# Install: python -m pip install openai
# Requires OPENROUTER_API_KEY for OpenRouter requests.

import json
import functools
import ex6
import openai
import os
import base64
import copy
import threading
from datetime import date
from _ex6.provider_util import log_invoke


@functools.cache
def _client(api_key):
    """One pooled client per key; a client per call leaks sockets until gc."""
    return openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


DAILY_LIMIT = 25.0  # $ per day across all ex6 processes; None = no limit
_spend_lock = threading.Lock()


def spent_today() -> float:
    try:
        data = json.loads((ex6.get_folder("provider_openrouter") / "spend.json").read_text())
    except (OSError, ValueError):
        return 0.0
    return data["cost"] if data.get("date") == str(date.today()) else 0.0


def _add_spend(cost: float):
    path = ex6.get_folder("provider_openrouter") / "spend.json"
    with _spend_lock:
        data = {"date": str(date.today()), "cost": spent_today() + cost}
        path.with_suffix(".tmp").write_text(json.dumps(data))
        os.replace(path.with_suffix(".tmp"), path)


@ex6.command
def usage(tui):
    """Show today's OpenRouter spending."""
    limit = "no limit" if DAILY_LIMIT is None else f"${DAILY_LIMIT:.2f}"
    ex6.text_panel(tui, [f"OpenRouter today: ${spent_today():.4f} / {limit}"])


@functools.cache
def _models() -> dict:
    """OpenRouter /models by id, fetched once per process."""
    import urllib.request
    with urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30) as r:
        return {m["id"]: m for m in json.load(r)["data"]}


@ex6.handler
def supports_audio(ctx: ex6.Context) -> bool:
    """True if ctx uses this provider and OpenRouter lists audio input for its model."""
    if ctx.get_invoker() is not invoke_openrouter:
        return False
    m = _models().get(ctx.model.split(":")[0])
    return bool(m) and "audio" in m["architecture"]["input_modalities"]


def _reasoning(model: str, level: str) -> dict | None:
    """ctx.reasoning clamped to the model's supported_efforts; None if OpenRouter lists no efforts for it."""
    info = (_models().get(model.split(":")[0]) or {}).get("reasoning") or {}
    supported = sorted(info.get("supported_efforts") or [], key=ex6.EFFORTS.index)
    if not supported:
        return None
    return {"effort": ex6.clamp_effort(level, supported)}


def _merge_reasoning_details(acc: list, entries: list):
    """Stream fragments share (type, index); concatenate their string fields."""
    for e in entries:
        last = acc[-1] if acc else None
        if last and "index" in e and last.get("index") == e["index"] and last.get("type") == e.get("type"):
            for k, v in e.items():
                if isinstance(v, str) and k not in ("type", "format", "id"):
                    last[k] = last.get(k, "") + v
                else:
                    last[k] = v
        else:
            acc.append(dict(e))


def cache_manually(ctx: ex6.Context, ttl="1h"):
    """Mark a context for long-lived caching (cache_control on last system msg + tools)."""
    ctx.app.plugin_data.setdefault("provider:cached_contexts", {})[ctx.name] = ttl
    ctx.app.debug_print(f"[cache] registered {ctx.name} (ttl={ttl})")


def _apply_cache_control(content: str | list[dict], cc: dict) -> list[dict]:
    """Add cache_control to a message content field. Returns array-format content."""
    blocks: list[dict]
    if isinstance(content, str):
        blocks = [{"type": "text", "text": content}]
    else:
        blocks = copy.deepcopy(content)
    if blocks:
        blocks[-1]["cache_control"] = cc
    return blocks


def _data_url(attachment):
    if not os.path.isfile(attachment.path):
        raise ValueError(f"Attachment file is missing: {attachment.path}")
    with open(attachment.path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{attachment.mime_type};base64,{encoded}"


def _tool_content(result: ex6.ToolResult):
    if not result.attachments:
        return result.text
    content: list[dict] = [{"type": "text", "text": result.text}]
    for attachment in result.attachments:
        url = _data_url(attachment)
        if isinstance(attachment, ex6.ImageAttachment):
            content.append({"type": "image_url", "image_url": {"url": url, "detail": attachment.detail}})
        elif isinstance(attachment, ex6.AudioAttachment):
            # OpenRouter drops input_audio parts in tool messages, but forwards audio data URLs in image_url.
            content.append({"type": "image_url", "image_url": {"url": url}})
        else:
            raise ValueError(f"Unsupported attachment type: {type(attachment).__name__}")
    return content


def msg_to_dict(m: ex6.Message, ctx: ex6.Context):
    value = m.get_msg(ctx)
    content = _tool_content(value) if isinstance(value, ex6.ToolResult) else value
    if m.attachments:
        content = [{"type": "text", "text": content}]
        for token, attachment in m.attachments.items():
            content += [{"type": "text", "text": token},
                        {"type": "image_url", "image_url": {"url": _data_url(attachment), "detail": attachment.detail}}]
    d: dict = {"role": m.role, "content": content}
    if m.tool_calls:
        d["tool_calls"] = [
            {"id": tc["id"], "type": "function",
             "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
            for tc in m.tool_calls
        ]
    if m.tool_call_id:
        d["tool_call_id"] = m.tool_call_id
    state = m.provider_state or {}
    if state.get("provider") == "openrouter" and state.get("model") == ctx.model:
        d["reasoning_details"] = state["reasoning_details"]
    return d



@ex6.handler(order=100)
def invoke_llm(ctx: ex6.Context):
    return invoke_openrouter


def invoke_openrouter(ctx: ex6.Context):
    messages = [msg_to_dict(m, ctx) for m in ctx.get_messages()]

    tools = ctx.get_tool_schemas() or None

    spent = spent_today()
    if DAILY_LIMIT is not None and spent >= DAILY_LIMIT:
        result = ex6.LLMResult(error=f"daily OpenRouter limit exceeded (${spent:.2f}/${DAILY_LIMIT:.2f})")
        log_invoke(ctx, "openrouter", messages, tools, result)
        yield result
        return

    if ctx.get_native_tools():
        result = ex6.LLMResult(error=f"openrouter provider supports no native tools: {ctx.get_native_tools()}")
        log_invoke(ctx, "openrouter", messages, tools, result)
        yield result
        return

    # Anthropic prompt caching
    if ctx.model.startswith("anthropic/"):
        # 1h cache on last system message + tools (if ctx was registered via cache())
        cached_contexts = ctx.app.plugin_data.setdefault("provider:cached_contexts", {})
        if ctx.name in cached_contexts:
            ttl = cached_contexts[ctx.name]
            cc = {"type": "ephemeral", "ttl": ttl}
            # Only cache last system msg (prefix-based, covers everything before it)
            for msg in reversed(messages):
                if msg["role"] == "system":
                    msg["content"] = _apply_cache_control(msg["content"], cc)
                    break
            if tools:
                tools[-1]["function"]["cache_control"] = cc
        # Ephemeral breakpoint on last message (cache entire conversation prefix)
        # Using [-1] not [-2]: assistant+tool_calls msgs have empty content and
        # Anthropic silently ignores cache_control on them, breaking caching.
        if len(messages) >= 2:
            target = messages[-1]
            content = target["content"]
            already_cached = (isinstance(content, list) and content
                              and "cache_control" in content[-1])
            if not already_cached:
                target["content"] = _apply_cache_control(
                    content, {"type": "ephemeral"})

    body = {}
    if ctx.model.startswith("anthropic/"):
        body["provider"] = {"order": ["Anthropic"], "allow_fallbacks": False}

    ctx.app.debug_print(f"[invoke] model={ctx.model} msgs={len(messages)}")
    try:
        reasoning = _reasoning(ctx.model, ctx.reasoning)  # fetches /models once
        if reasoning:
            body["reasoning"] = reasoning
        response = _client(os.environ.get("OPENROUTER_API_KEY", "")).chat.completions.create( # type: ignore[arg-type]
            model=ctx.model,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            tools=tools,
            timeout=300,  # per read; high-effort models can think for minutes before the first token
            extra_body=body,
        )
    except Exception as e:
        ctx.app.debug_print(f"[invoke] API EXCEPTION: {e}")
        result = ex6.LLMResult(error=str(e))
        log_invoke(ctx, "openrouter", messages, tools, result)
        yield result
        return

    ctx.app.debug_print("[invoke] stream started")
    input_tokens, output_tokens, cached_tokens, cache_write_tokens = 0, 0, 0, 0
    provider_cost = None  # OpenRouter may return cost directly
    raw_usage = {}
    finish_reason = "stop"
    tool_calls_acc = {}
    reasoning_details = []
    chunk_count = 0
    text = ""

    try:
        for chunk in response:
            chunk_count += 1
            delta = chunk.choices[0].delta if chunk.choices else None

            if delta and delta.content:
                text += delta.content
                yield ex6.ResponseChunk("text", delta.content)

            # CoT (OpenRouter reasoning field)
            reasoning = getattr(delta, 'reasoning', None) if delta else None
            if reasoning:
                yield ex6.ResponseChunk("cot", reasoning)
            details = getattr(delta, 'reasoning_details', None) if delta else None
            if details:
                _merge_reasoning_details(reasoning_details, details)

            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {"id": tc.id, "name": "", "args": ""}
                    if tc.function:
                        if tc.function.name:
                            tool_calls_acc[idx]["name"] = tc.function.name
                        if tc.function.arguments:
                            tool_calls_acc[idx]["args"] += tc.function.arguments

            if chunk.choices and chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

            if hasattr(chunk, 'usage') and chunk.usage:
                raw_usage = chunk.usage.model_dump()
                input_tokens = chunk.usage.prompt_tokens or 0
                output_tokens = chunk.usage.completion_tokens or 0
                details = getattr(chunk.usage, 'prompt_tokens_details', None)
                if details:
                    cached_tokens = getattr(details, 'cached_tokens', 0) or 0
                    cache_write_tokens = getattr(details, 'cache_write_tokens', 0) or 0
                provider_cost = getattr(chunk.usage, 'cost', None)
    except Exception as e:
        ctx.app.debug_print(f"[invoke] stream exception: {e}")
        result = ex6.LLMResult(error=str(e))
        log_invoke(ctx, "openrouter", messages, tools, result, text)
        yield result
        return
    finally:
        response.close()
    ctx.app.debug_print(f"[invoke] stream done, {chunk_count} chunks, finish={finish_reason}")

    tool_calls = []
    error = None
    for tc in tool_calls_acc.values():
        try:
            tc["args"] = json.loads(tc["args"]) if tc["args"] else {}
        except json.JSONDecodeError as e:
            error = f"malformed tool args for {tc['name']}: {e}: {tc['args'][:500]!r}"
        if not error and not isinstance(tc["args"], dict):
            error = f"malformed tool args for {tc['name']}: not an object: {tc['args']!r}"
        tool_calls.append(tc)

    cost = provider_cost or 0
    if provider_cost is None:
        ctx.app.debug_print(f"[invoke] no provider-reported cost for {ctx.model}, counting $0")
    _add_spend(cost)

    if error:
        tool_calls = []
    state = {"provider": "openrouter", "model": ctx.model, "reasoning_details": reasoning_details} if reasoning_details else None
    result = ex6.LLMResult(input_tokens, output_tokens, tool_calls, finish_reason, cost=cost, error=error, provider_state=state,
                           cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens, raw_usage=raw_usage)
    ctx.app.debug_print(f"[invoke] result: in={input_tokens} out={output_tokens} cost=${cost:.4f} cached_tokens={cached_tokens} cache_write_tokens={cache_write_tokens} tools={len(tool_calls)}")
    log_invoke(ctx, "openrouter", messages, tools, result, text)
    yield result
