# Where do tokens go? Usage by model / agent, then context composition by message kind and tool.
# "sent" = chars x number of invokes the message was sent in (what fills context windows; mostly cached).
# "unique" = chars counted once (new content). Token estimate ~ chars/4.
# usage: python analysis/tokens.py [WHERE] [top=15]
import collections, json, re, sys
from db import db, blob, invokes, role, text, tool_results, where, short

w = where()
top = int(sys.argv[2]) if len(sys.argv) > 2 else 15


def k(n): return f"{n / 1000:8.0f}k"


def usage(group_fn, title):
    g = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])
    for r in invokes(w, "ctx, model, input_tokens, cached_tokens, cache_write_tokens, output_tokens, cost"):
        a = g[group_fn(r)]
        a[0] += 1
        for i, col in enumerate(["input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens"], 1):
            a[i] += r[col] or 0
        a[5] += r["cost"] or 0
    print(f"\n== {title}\n{'':40} {'invokes':>7} {'input':>9} {'cached':>9} {'c_write':>9} {'output':>9} {'hit%':>5} {'in/inv':>9}  cost")
    for name, (n, inp, cached, cw, out, cost) in sorted(g.items(), key=lambda kv: -kv[1][1])[:top]:
        print(f"{name[:40]:40} {n:7} {k(inp)} {k(cached)} {k(cw)} {k(out)} {100 * cached / max(inp, 1):5.0f} {k(inp / n)}  ${cost:.2f}")


usage(lambda r: r["model"], "usage by model")
usage(lambda r: re.sub(r"[._]?[0-9a-f]{5}$|[._\d]+$", "", r["ctx"].split(".")[0]), "usage by agent (ctx name, forks merged)")

# call_id -> tool name, from the uniform output column
names = {}
for (out,) in db.execute(f"SELECT output FROM invokes WHERE {w}"):
    for c in json.loads(out or "{}").get("tool_calls") or []:
        names[c["id"]] = (c["name"], c.get("args"))

refs = db.execute(f"SELECT value, count(*) FROM (SELECT messages FROM invokes WHERE {w}) i, json_each(i.messages) GROUP BY value").fetchall()
kinds = collections.defaultdict(lambda: [0, 0, 0])  # count, unique chars, sent chars
results = []  # (sent, chars, refs, name, args, text)
for h, n in refs:
    m = blob(h)
    if not isinstance(m, dict): continue
    trs = tool_results(m)
    if not trs:
        kinds[role(m)][0] += 1
        kinds[role(m)][1] += len(text(m))
        kinds[role(m)][2] += len(text(m)) * n
    for cid, t in trs:
        name, args = names.get(cid, ("?", None))
        kinds["tool:" + name][0] += 1
        kinds["tool:" + name][1] += len(t)
        kinds["tool:" + name][2] += len(t) * n
        results.append((len(t) * n, len(t), n, name, args, t))

for (h, n, ctx) in db.execute(f"SELECT tools, count(*), min(ctx) FROM invokes WHERE {w} GROUP BY tools"):
    c = len(json.dumps(blob(h)))
    kinds["tool schemas"][0] += 1
    kinds["tool schemas"][1] += c
    kinds["tool schemas"][2] += c * n

print(f"\n== context composition (chars)\n{'':32} {'msgs':>7} {'unique':>9} {'sent':>9} {'avg':>7}")
for name, (n, u, s) in sorted(kinds.items(), key=lambda kv: -kv[1][2])[:top * 2]:
    print(f"{name[:32]:32} {n:7} {k(u)} {k(s)} {u // max(n, 1):7}")

print(f"\n== biggest tool results by sent chars (result chars x invokes carried)")
for sent, chars, n, name, args, t in sorted(results, key=lambda x: -x[0])[:top]:
    print(f"{k(sent)} = {chars:6} x {n:<4} {name} {short(args, 120)}")
    print(f"            {short(t, 150)}")
