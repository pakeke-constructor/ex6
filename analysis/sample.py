# Read actual content.
# usage: python analysis/sample.py invokes [n=3] [WHERE]   random invokes: newest input messages + output
#        python analysis/sample.py calls [n=5] [WHERE]     random tool calls: args + result
#        python analysis/sample.py show ID [max_chars=1500] full transcript of one invoke (#ID from other scripts)
import json, random, sys
from db import db, blob, invokes, calls, role, text, short

mode = sys.argv[1] if len(sys.argv) > 1 else "invokes"
n = int(sys.argv[2]) if len(sys.argv) > 2 else (1500 if mode == "show" else 3 if mode == "invokes" else 5)
w = sys.argv[3] if len(sys.argv) > 3 else "1"


def header(r):
    print(f"\n{'=' * 100}\n#{r['id']} {r['ts']} {r['ctx']} {r['model']} in={r['input_tokens']} cached={r['cached_tokens']} "
          f"out={r['output_tokens']} {r['finish_reason']} {r['error'] or ''}\n{r['cwd']}")


def show_msg(m, limit):
    if not isinstance(m, dict): return
    calls_ = [(c["name"], c.get("args")) for c in m.get("tool_calls") or []]
    if m.get("type") == "function_call": calls_.append((m["name"], m["arguments"]))
    calls_ += [(b["name"], b["input"]) for b in m.get("content") or [] if isinstance(b, dict) and b.get("type") == "tool_use"]
    t = text(m)
    if t: print(f"--- {role(m)} ({len(t)} chars)\n{t[:limit]}{'…' if len(t) > limit else ''}")
    for name, args in calls_: print(f"--- call {name} {short(args, limit)}")


def show_output(r, limit):
    out = json.loads(r["output"] or "{}")
    print(f"--- OUTPUT\n{(out.get('text') or '')[:limit]}")
    for c in out.get("tool_calls") or []: print(f"--- call {c['name']} {short(c.get('args'), limit)}")


if mode == "show":
    r = invokes(f"id={n}")[0]
    header(r)
    for h in json.loads(r["messages"]): show_msg(blob(h), int(sys.argv[3]) if len(sys.argv) > 3 else 1500)
    show_output(r, 100_000)

elif mode == "invokes":
    ids = [i for (i,) in db.execute(f"SELECT id FROM invokes WHERE {w}")]
    for i in sorted(random.sample(ids, min(n, len(ids)))):
        r = invokes(f"id={i}")[0]
        header(r)
        ms = [blob(h) for h in json.loads(r["messages"])]
        last = max([j for j, m in enumerate(ms) if isinstance(m, dict) and role(m) == "assistant"], default=-1)
        for m in ms[last + 1:]: show_msg(m, 800)
        show_output(r, 1500)

elif mode == "calls":
    for c in random.sample(cs := calls(w), min(n, len(cs))):
        print(f"\n{'=' * 100}\n#{c['invoke']} {c['ts']} {c['ctx']} {c['model']} {c['name']}")
        print(f"args: {short(c['args'], 1000)}")
        r = c["result"] or "<no result>"
        print(f"result ({len(r)} chars):\n{r[:1500]}")
