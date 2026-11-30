# Invoke-level errors + tool calls that failed (ERROR: / [exit code N]), grouped.
# usage: python analysis/errors.py [WHERE] [examples_per_group=3]
import collections, sys
from db import invokes, calls, where, short, shape, is_error

w = where()
n_ex = int(sys.argv[2]) if len(sys.argv) > 2 else 3

print("== invoke errors (provider/backend)")
groups = collections.defaultdict(list)
for r in invokes(f"({w}) AND error IS NOT NULL", "id, ts, ctx, model, error"):
    groups[shape(r["error"], 120)].append(r)
for k, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"{len(rs):5}  {k}")
    for r in rs[:n_ex]:
        print(f"         #{r['id']} {r['ts']} {r['ctx']} {r['model']}")

print("\n== tool errors by tool")
cs = calls(w)
total = collections.Counter(c["name"] for c in cs)
by_tool = collections.defaultdict(list)
for c in cs:
    if is_error(c["result"]): by_tool[c["name"]].append(c)
for name, es in sorted(by_tool.items(), key=lambda kv: -len(kv[1])):
    print(f"\n{len(es):5}/{total[name]:<6} {name}  ({100 * len(es) / total[name]:.1f}%)")
    for k, n in collections.Counter(shape(c["result"]) for c in es).most_common(8):
        print(f"   {n:4}  {k}")
    for c in es[:n_ex]:
        print(f"     #{c['invoke']} {c['ctx']}  args={short(c['args'], 200)}")
        print(f"        -> {short(c['result'], 200)}")

missing = sum(c["result"] is None for c in cs)
print(f"\n{missing} calls with no logged result (run stopped / last invoke of a ctx)")
