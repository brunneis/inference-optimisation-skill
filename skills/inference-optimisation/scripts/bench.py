#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, LM Studio, Ollama's /v1 ...). Standard library only.

  python3 bench.py run   configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  python3 bench.py gates configs/NAME.json [--context N] [--speed-floor TOKS]
  python3 bench.py show  [ledger.jsonl]

Config (JSON):
  {
    "name": "ctl-a",                              # unique run name (ledger key)
    "base_url": "http://127.0.0.1:8000",
    "model": "my-model",                           # served model name
    "api_key_env": "MY_SERVER_KEY",                # optional: Bearer key read from this env var (or "api_key")
    "launch": ["docker", "run", "-d", "..."],      # optional; omit to benchmark an already-running server
    "stop":   ["docker", "stop", "-t", "60", "srv"],  # optional; run after a drain wait
    "health_timeout_s": 900,
    "concurrency": 4,                              # N for the cN test
    "prefill_lengths": [4096, 32768],              # prompt tokens for cold prefill (sized with the server's tokenizer)
    "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},  # merged into every request
    "temperature": 0.6,
    "memory": {"cap_gib": 46, "probe": ["bash", "mem.sh", "srv"], "interval_s": 3},  # probe prints bytes
    "busy": {"probe": ["bash", "inflight.sh"], "max_wait_s": 1800},  # shared server: see "Shared servers" below
    "require_ac": true,                            # refuse to run on battery (Linux / macOS)
    "context_tokens": 262144,                      # gates: the advertised context window
    "gates": {"reasoning_body": {"chat_template_kwargs": {"enable_thinking": true}},
              "speed_floor": 40, "skip": []}       # gates: see below
  }

Measurements (all token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of --reps), c1_all, cN_aggregate (wall clock), cN_per_stream,
  prefill_<L> (prompt_tokens / TTFT on a unique cold prompt), long-context needle retrieval (--long),
  mem_peak_gib, flags (LOOP, REQ_FAIL, ON_BATTERY, MEM_CAP, BUSY).
  When the server reports llama.cpp-style `timings` (llama.cpp, many forks): c1_engine_decode (the engine's own
  predicted_per_second, without network or queueing) and spec_accept (draft tokens accepted / drafted).
  Prompt sizes come from a two-point calibration against the server's own tokenizer (tokens_per_word in the
  ledger), so "32768" really is ~32768 prompt tokens. Results are appended to ledger.jsonl.
The server is left running after a run (the next run's launch stops it first); stop it yourself when done.

Shared servers: if the server also serves real users, "busy.probe" is a command that prints how many *other*
requests are in flight (0 = quiet). scripts/inflight.py reads llama.cpp /slots or vLLM/SGLang /metrics; those
count bench.py's own request too, so add "counts_self": true. They cannot see a request that waits in the
engine's queue when every slot is busy, which is exactly what happens during the cN burst when N equals the
slot count: there, only a gateway-side count of other clients (e.g. in-flight rows in your router's database)
is reliable. Cold-prompt samples (prefill, long, gates) get a new unique prompt on every retry. Each sample waits for quiet before it starts, the probe is polled while it runs, and a sample that
overlapped someone else's request is discarded and retried (reported as busy_discarded). Without it, results
on a busy server are noise.

Gates (references/publishing.md §4): load, chat, reasoning, tools round trip, context (needles at ~85% of
context_tokens, answered exactly), speed (single-user decode >= speed_floor). Writes gates.jsonl; exits 0 only
when every gate that was not skipped passes. Skip gates that don't apply, e.g. "skip": ["reasoning"].
"""
import json, os, random, statistics, string, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()
DEFAULT_TOKENS_PER_WORD = 1.3   # only used if calibration fails; the ledger says which was used


def load(path):
    with open(path) as f:
        return json.load(f)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Server:
    def __init__(self, cfg):
        self.cfg, self.base = cfg, cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        key = cfg.get("api_key") or (os.environ.get(cfg["api_key_env"], "") if cfg.get("api_key_env") else "")
        if cfg.get("api_key_env") and not key:
            sys.exit(f"api_key_env: ${cfg['api_key_env']} is not set")
        self.headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        self.busy = None          # set by run(): Busy guard for shared servers

    def get(self, path, timeout=5):
        req = urllib.request.Request(self.base + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def post(self, body, timeout=7200):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=self.headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def body(self, messages, max_tokens, temperature=None, extra=None, stream=True):
        b = {"model": self.cfg["model"], "messages": messages, "max_tokens": max_tokens, "stream": stream,
             "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature}
        if stream:
            b["stream_options"] = {"include_usage": True}
        b.update(self.cfg.get("extra_body", {}))
        b.update(extra or {})
        return b

    def chat(self, prompt, max_tokens, temperature=None, timeout=7200, extra=None):
        """Stream one chat completion. Returns ttft, decode tok/s, prompt/completion tokens (server usage),
        content and reasoning separately, and the engine's `timings` when it sends them.
        `prompt` may be a function returning (prompt, meta): it is called again for every attempt, so a
        sample retried by the busy guard gets a fresh unique prompt instead of a prefix-cache hit
        (meta, e.g. the needle codes, comes back as r["meta"])."""
        def once():
            p, meta = prompt() if callable(prompt) else (prompt, None)
            r = self._chat(p, max_tokens, temperature, timeout, extra)
            r["meta"] = meta
            return r
        return self.busy.sample(once) if self.busy else once()

    def _chat(self, prompt, max_tokens, temperature, timeout, extra):
        body = self.body([{"role": "user", "content": prompt}], max_tokens, temperature, extra)
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=self.headers)
        t0 = time.monotonic(); t_first = None; content = []; reasoning = []; usage = {}; timings = {}; finish = None
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    finish = ch.get("finish_reason") or finish
                    c, rs = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                    if c or rs:
                        if t_first is None:
                            t_first = time.monotonic()
                        content.append(c); reasoning.append(rs)
        t_end = time.monotonic()
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        text = "".join(content)
        return {"ttft": t_first - t0, "decode": decode, "completion_tokens": ct, "prompt_tokens": pt,
                "wall": t_end - t0, "t0": t0, "t_end": t_end, "text": text + "".join(reasoning),
                "content": text, "reasoning": "".join(reasoning), "timings": timings, "finish": finish}


class Busy:
    """Shared-server guard: wait for quiet before a sample, poll while it runs, retry samples that overlapped."""

    def __init__(self, bcfg):
        self.probe, self.max_wait = bcfg["probe"], bcfg.get("max_wait_s", 1800)
        self.interval, self.retries = bcfg.get("interval_s", 1), bcfg.get("retries", 20)
        self.counts_self = bcfg.get("counts_self", False)   # probe sees our own requests too (engine-side probes)
        self.discarded, self.gave_up = 0, False

    def others(self, own=0):
        try:
            n = int(subprocess.run(self.probe, capture_output=True, text=True, timeout=30).stdout.strip() or 0)
        except Exception:
            return 0
        return max(0, n - own) if self.counts_self else max(0, n)

    def wait_quiet(self):
        end = time.monotonic() + self.max_wait
        while self.others() > 0:
            if time.monotonic() > end:
                return False
            time.sleep(self.interval)
        return True

    def sample(self, fn, own=1):
        for attempt in range(self.retries + 1):
            if not self.wait_quiet():
                self.gave_up = True
                log(f"server never went quiet in {self.max_wait}s; measuring anyway (flagged BUSY)")
                return fn()
            seen, stop = [0], threading.Event()

            def poll():
                while not stop.wait(self.interval):
                    seen[0] = max(seen[0], self.others(own))
            t = threading.Thread(target=poll, daemon=True); t.start()
            try:
                r = fn()
            finally:
                stop.set(); t.join()
            seen[0] = max(seen[0], self.others())
            if not seen[0]:
                return r
            self.discarded += 1
            log(f"sample overlapped {seen[0]} other request(s): discarded, retrying")
        self.gave_up = True
        return r


def looping(text, n=8, thresh=0.5):
    """Degenerate-output flag: share of repeated word n-grams."""
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3, tokens_per_word=DEFAULT_TOKENS_PER_WORD):
    """Unique filler document of ~`tokens` tokens with `needles` retrieval codes at spread depths.
    Sized with the calibrated tokens_per_word; the real count still comes back as prompt_tokens."""
    rng = random.Random(seed)
    n_words = max(1, int(tokens / tokens_per_word))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "  # defeats prefix caching
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def calibrate(srv):
    """Prompt tokens per filler word, from the server's own tokenizer: two sizes, so the chat template's fixed
    overhead cancels out. Nominal-size prompts were off by 35% (DeepSeek) to 2x (other tokenizers) without it."""
    pts = []
    for n in (400, 2000):
        r = srv.chat(lambda: document(n, seed=n, needles=0, tokens_per_word=1.0), 1, temperature=0.0)
        pts.append((n, r["prompt_tokens"]))
    (w1, t1), (w2, t2) = pts
    if not (t1 and t2 and t2 > t1):
        return None
    return round((t2 - t1) / (w2 - w1), 4)


def on_ac():
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        import glob
        vals = []
        for p in glob.glob("/sys/class/power_supply/*/online"):
            with open(p) as f:
                vals.append(f.read().strip())
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.peak, self.tripped, self.stop = mcfg, on_trip, 0, False, threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self.stop.wait(self.mcfg.get("interval_s", 3)):
            try:
                b = int(subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30).stdout.strip() or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def start(cfg, srv, res):
    """Launch (or find) the server; returns the memory watchdog or None. Sets res['error'] on failure."""
    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return watch
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable (or the API key is wrong) and no launch command given")
        if watch:
            watch.start()
    return watch


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6):
    cfg = load(cfg_path)
    srv, res, flags = Server(cfg), {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, []
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")
    watch = start(cfg, srv, res)
    if res.get("error"):
        return finish(res, flags, watch, srv)
    if cfg.get("busy", {}).get("probe"):
        srv.busy = Busy(cfg["busy"])
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        r = srv.chat("Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)

        tpw = calibrate(srv)
        res["tokens_per_word"] = tpw or f"default {DEFAULT_TOKENS_PER_WORD} (calibration failed)"
        tpw = tpw or DEFAULT_TOKENS_PER_WORD

        c1, eng, drafted, accepted = [], [], 0, 0
        for i in range(reps):
            r = srv.chat(PROMPTS[i % len(PROMPTS)], 512)
            if r["decode"]:
                c1.append(round(r["decode"], 2))
            t = r["timings"]
            if t.get("predicted_per_second"):
                eng.append(round(t["predicted_per_second"], 2))
            drafted += t.get("draft_n") or 0
            accepted += t.get("draft_n_accepted") or 0
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        if eng:
            res["c1_engine_decode"] = round(statistics.median(eng), 2)
        if drafted:
            res["spec_accept"] = round(accepted / drafted, 3)
        log("c1 median", res["c1_decode"], c1, *(["engine", res["c1_engine_decode"]] if eng else []),
            *(["spec accept", res["spec_accept"]] if drafted else []))

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            def burst():
                with ThreadPoolExecutor(n) as ex:
                    return list(ex.map(lambda i: srv._chat(PROMPTS[i % len(PROMPTS)], 512, None, 7200, None), range(n)))
            rs = srv.busy.sample(burst, own=n) if srv.busy else burst()
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2)
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"])

        for L in cfg.get("prefill_lengths", [4096, 32768]):
            r = srv.chat(lambda: document(L, seed=L, tokens_per_word=tpw), 1, temperature=0.0)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", r["prompt_tokens"], "tokens")

        if long_ctx:
            r = srv.chat(lambda: document(long_ctx, seed=7, tokens_per_word=tpw), 256, temperature=0.0)
            codes = r["meta"]
            res["long"] = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                           "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                           "decode": r["decode"] and round(r["decode"], 2),
                           # only the answer counts: a code seen in the reasoning but not answered is a miss
                           "retrieval": f"{sum(c in r['content'] for c in codes)}/{len(codes)}"}
            log("long", res["long"])
        res["ok"] = True
    except Exception as e:
        res.update(ok=False, error=repr(e)); flags.append("REQ_FAIL")
    return finish(res, flags, watch, srv)


def finish(res, flags, watch, srv=None):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.tripped:
            flags.append("MEM_CAP"); res["ok"] = False
    if srv is not None and srv.busy:
        res["busy_discarded"] = srv.busy.discarded
        if srv.busy.gave_up:
            flags.append("BUSY"); res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY"); res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- gates (references/publishing.md §4)

TOOL = {"type": "function", "function": {
    "name": "lookup_code", "description": "Look up the access code stored under a key.",
    "parameters": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}}


def gate_chat(srv, cfg):
    r = srv.post(srv.body([{"role": "user", "content": "Reply with exactly the word OK and nothing else."}],
                          512, 0.0, stream=False))
    c = r["choices"][0]
    text = (c["message"].get("content") or "").strip()
    return c.get("finish_reason") == "stop" and text.strip(" .").upper() == "OK", f"finish={c.get('finish_reason')} content={text[:60]!r}"


def gate_reasoning(srv, cfg):
    a, b = random.Random(cfg["name"]).randint(100, 999), random.Random(cfg["name"] + "b").randint(10, 99)
    extra = cfg.get("gates", {}).get("reasoning_body", {})
    r = srv.post(srv.body([{"role": "user", "content": f"What is {a} * {b}? Think it through, then give only the number."}],
                          4096, 0.0, extra=extra, stream=False))
    m = r["choices"][0]["message"]
    think = m.get("reasoning_content") or m.get("reasoning") or ""
    content = (m.get("content") or "").replace(",", "")
    ok = bool(think.strip()) and str(a * b) in content and "<think>" not in content
    return ok, f"reasoning {len(think)} chars, content={content.strip()[:60]!r}, expected {a * b}"


def gate_tools(srv, cfg):
    code = "".join(random.Random(cfg["name"]).choices(string.ascii_uppercase + string.digits, k=10))
    msgs = [{"role": "user", "content": "Use the lookup_code tool to fetch the code stored under the key 'vault', then tell me the code."}]
    r = srv.post({**srv.body(msgs, 2048, 0.0, stream=False), "tools": [TOOL]})
    m = r["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] != "lookup_code":
        return False, f"no lookup_code call (content={str(m.get('content'))[:60]!r})"
    args = json.loads(calls[0]["function"].get("arguments") or "{}")
    msgs += [{"role": "assistant", "content": m.get("content"), "tool_calls": calls[:1]},
             {"role": "tool", "tool_call_id": calls[0].get("id") or "call_0", "content": json.dumps({"code": code})}]
    r = srv.post({**srv.body(msgs, 2048, 0.0, stream=False), "tools": [TOOL]})
    text = r["choices"][0]["message"].get("content") or ""
    return code in text and args.get("key") == "vault", f"args={args}, answer quotes code: {code in text}"


def gate_context(srv, cfg, ctx):
    tpw = calibrate(srv) or DEFAULT_TOKENS_PER_WORD
    r = srv.chat(lambda: document(int(ctx * 0.85), seed=85, tokens_per_word=tpw), 512, temperature=0.0)
    codes = r["meta"]
    found = sum(c in r["content"] for c in codes)
    return found == len(codes), f"{found}/{len(codes)} needles in the answer over {r['prompt_tokens']} prompt tokens ({r['ttft']:.0f} s TTFT)"


def gate_speed(srv, cfg, floor):
    rs = [srv.chat(PROMPTS[i], 1024, temperature=0.0) for i in range(3)]
    d = statistics.median(x["decode"] or 0 for x in rs)
    return (floor is None or d >= floor), f"c1 decode median {d:.1f} tok/s (floor {floor})"


def gates(cfg_path, ctx=None, floor=None):
    cfg = load(cfg_path)
    srv, res = Server(cfg), {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "gates": {}}
    g = cfg.get("gates", {})
    ctx = ctx or cfg.get("context_tokens")
    floor = floor if floor is not None else g.get("speed_floor")
    watch = start(cfg, srv, res)
    if cfg.get("busy", {}).get("probe"):
        srv.busy = Busy(cfg["busy"])   # the speed and context gates must not measure other users' traffic
    load_ok = not res.get("error") and any(m.get("id") == cfg["model"] for m in srv.get("/v1/models").get("data", []))
    res["gates"]["load"] = {"ok": load_ok, "detail": res.get("error") or f"/v1/models lists {cfg['model']}: {load_ok}"}
    plan = [("chat", lambda: gate_chat(srv, cfg)), ("reasoning", lambda: gate_reasoning(srv, cfg)),
            ("tools", lambda: gate_tools(srv, cfg)),
            ("context", (lambda: gate_context(srv, cfg, ctx)) if ctx else None),
            ("speed", lambda: gate_speed(srv, cfg, floor))]
    for name, fn in plan if load_ok else []:
        if name in g.get("skip", []):
            res["gates"][name] = {"ok": None, "detail": "skipped (config)"}
            continue
        if fn is None:
            res["gates"][name] = {"ok": False, "detail": "context_tokens not set (config or --context)"}
            continue
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"error: {e!r}"[:300]
        res["gates"][name] = {"ok": ok, "detail": detail}
        log(f"gate {name}: {'PASS' if ok else 'FAIL'}  {detail}")
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
    res["ok"] = all(v["ok"] is not False for v in res["gates"].values()) and load_ok
    if srv.busy:
        res["busy_discarded"] = srv.busy.discarded
        if srv.busy.gave_up:
            res["flags"] = ["BUSY"]; res["ok"] = False
    with open("gates.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    with open(path) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", "c1_engine_decode", "spec_accept", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    keys = [k for k in keys if any(k in d for d in rows)]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(d["name"][:24].ljust(24) + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys) + "  " + ",".join(d.get("flags", [])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show", "gates"):
        sys.exit(__doc__)
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if a[0] == "show":
        show(*(a[1:2]))
    elif a[0] == "gates":
        r = gates(a[1], ctx=int(opt("--context")) if opt("--context") else None,
                  floor=float(opt("--speed-floor")) if opt("--speed-floor") else None)
        sys.exit(0 if r["ok"] else 1)
    else:
        run(a[1], long_ctx=int(opt("--long")) if opt("--long") else None, skip_cn="--skip-cN" in a, reps=int(opt("--reps", 6)))
