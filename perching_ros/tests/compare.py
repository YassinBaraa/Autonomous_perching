#!/usr/bin/env python3
"""Compare two replays of the same video (the jsonl files of replay.py).

    python3 compare.py <reference.jsonl> <other.jsonl>
"""
import json
import math
import sys


def load(path):
    with open(path) as f:
        return [r for r in (json.loads(line) for line in f) if not r.get("header")]


def first_point(records):
    return next((i for i, r in enumerate(records, 1) if r.get("point")), None)


def losses(records):
    return sum(1 for r in records for e in r.get("events", []) if e[0] == "LOST")


a, b = load(sys.argv[1]), load(sys.argv[2])
n = min(len(a), len(b))
both = [(x, y) for x, y in zip(a, b) if x.get("point") and y.get("point")]
only = sum(1 for x, y in zip(a, b) if bool(x.get("point")) != bool(y.get("point")))
dist = sorted(math.dist(x["point"], y["point"]) for x, y in both)
size = sorted(abs(x["packet"]["size"] - y["packet"]["size"]) for x, y in both
              if (x.get("packet") or {}).get("size") and (y.get("packet") or {}).get("size"))
for name, rec in (("reference", a), ("other", b)):
    print(f"{name:9s}: {len(rec)} frames, {sum(1 for r in rec if r.get('point'))} with a point, "
          f"first at frame {first_point(rec)}, {losses(rec)} losses")
print(f"compared {n} frames: {len(both)} with a point in both, {only} with a point in only one")
if dist:
    print(f"point difference [px]: median {dist[len(dist) // 2]:.2f}, "
          f"95th percentile {dist[int(0.95 * (len(dist) - 1))]:.2f}, max {dist[-1]:.2f}")
if size:
    print(f"size difference [px]:  median {size[len(size) // 2]:.2f}, max {size[-1]:.2f}")
