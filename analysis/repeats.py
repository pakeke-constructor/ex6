# Back-to-back calls of the same tool within one agent: exact dupes, retries after an error, near-identical args.
# usage: python analysis/repeats.py [WHERE] [examples_per_kind=5] [min_similarity=0.9]
import collections, difflib, json, random, sys
from db import calls, where, short, is_error

w = where()
n_ex = int(sys.argv[2]) if len(sys.argv) > 2 else 5
min_sim = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9

by_agent = collections.defaultdict(list)
for c in calls(w):
    by_agent[(c["ctx_id"], c["ctx"])].append(c)

found = collections.defaultdict(list)  # kind -> [(prev, cur, sim)]
total = collections.Counter()
for seq in by_agent.values():
    for prev, cur in zip(seq, seq[1:]):
        total[cur["name"]] += 1
        if prev["name"] != cur["name"]: continue
        a = json.dumps(prev["args"], sort_keys=True)
        b = json.dumps(cur["args"], sort_keys=True)
        sim = 1.0 if a == b else difflib.SequenceMatcher(None, a[:2000], b[:2000]).ratio()
        if a == b:
            kind = "dupe"
        elif is_error(prev["result"]):
            kind = "retry_after_error"
        elif sim >= min_sim and prev["invoke"] != cur["invoke"]:
            kind = "similar"
        else:
            continue
        found[kind].append((prev, cur, sim))

for kind, pairs in found.items():
    print(f"\n== {kind}: {len(pairs)}")
    for name, n in collections.Counter(p[1]["name"] for p in pairs).most_common(12):
        print(f"   {n:5}/{total[name]:<6} {name}")
    for prev, cur, sim in random.sample(pairs, min(n_ex, len(pairs))):
        same_turn = " (same turn)" if prev["invoke"] == cur["invoke"] else ""
        print(f"\n  #{prev['invoke']}->#{cur['invoke']} {cur['ctx']} {cur['name']} sim={sim:.2f}{same_turn}")
        print(f"    prev: {short(prev['args'], 250)}")
        print(f"      -> {short(prev['result'] or '<no result>', 250)}")
        print(f"    cur:  {short(cur['args'], 250)}")
