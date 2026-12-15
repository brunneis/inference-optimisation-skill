#!/usr/bin/env python3
"""Print how many requests a model server is processing right now, for bench.py's "busy" guard.

  inflight.py http://127.0.0.1:8000 [--key-env NAME]

Tries, in order:
  /slots     llama.cpp server and forks: slots with is_processing
  /metrics   vLLM  vllm:num_requests_running (+ waiting),  SGLang  sglang:num_running_reqs (+ queue)
Prints the count (it includes bench.py's own request: use "counts_self": true in the busy config), or -1 if
the server exposes neither (bench.py then treats it as quiet, so prefer a gateway-side probe).
"""
import json, os, re, sys, urllib.request

METRICS = ("vllm:num_requests_running", "vllm:num_requests_waiting", "sglang:num_running_reqs", "sglang:num_queue_reqs")


def get(url, key):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.read().decode("utf-8", "replace")


def count(base, key=""):
    base = base.rstrip("/")
    try:
        slots = json.loads(get(base + "/slots", key))
        if isinstance(slots, list):
            return sum(bool(s.get("is_processing")) for s in slots)
    except Exception:
        pass
    try:
        text = get(base + "/metrics", key)
        vals = [float(m[1]) for name in METRICS
                for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})?\s+([0-9.eE+-]+)", text, re.M)]
        if vals:
            return int(round(sum(vals)))
    except Exception:
        pass
    return -1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    key = os.environ.get(sys.argv[sys.argv.index("--key-env") + 1], "") if "--key-env" in sys.argv else ""
    print(count(sys.argv[1], key))
