"""Tests for the harness scripts against a mock OpenAI-compatible server. Standard library only, no GPU.

    python3 -m unittest discover -s tests -v
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent / "skills" / "inference-optimisation"
SCRIPTS = SKILL / "scripts"
sys.path.insert(0, str(SCRIPTS))
import bench  # noqa: E402
import inflight  # noqa: E402

TOKENS_PER_WORD = 1.5      # the mock tokenizer
TEMPLATE_OVERHEAD = 12     # fixed chat-template tokens per request


class Mock(BaseHTTPRequestHandler):
    """OpenAI-ish server. Knobs on self.server: key, mode ('ok' | 'reasoning_only_codes' | 'no_tools'),
    busy_file + overlap_first (writes 1 there while the first measured stream runs)."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *_):
        pass

    def auth_ok(self):
        key = self.server.key
        return not key or self.headers.get("Authorization") == f"Bearer {key}"

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if not self.auth_ok():
            return self.reply(401, {"error": "bad key"})
        if self.path == "/v1/models":
            return self.reply(200, {"data": [{"id": "mock"}]})
        if self.path == "/slots" and self.server.slots:
            return self.reply(200, [{"id": i, "is_processing": i < self.server.active} for i in range(4)])
        if self.path == "/metrics":
            b = f"# HELP x\nvllm:num_requests_running{{model_name=\"mock\"}} {self.server.active}.0\nvllm:num_requests_waiting 0.0\n".encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            return
        self.reply(404, {})

    def do_POST(self):
        if not self.auth_ok():
            return self.reply(401, {"error": "bad key"})
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.lock:
            self.server.active += 1
        try:
            self.handle_chat(body)
        finally:
            with self.server.lock:
                self.server.active -= 1

    def handle_chat(self, body):
        msgs = body["messages"]
        prompt = " ".join(m.get("content") or "" for m in msgs if isinstance(m.get("content"), str))
        pt = int(len(prompt.split()) * TOKENS_PER_WORD) + TEMPLATE_OVERHEAD
        content, reasoning, calls = self.answer(body, msgs, prompt)
        n_out = min(body.get("max_tokens", 16), max(1, len(content.split()) + len(reasoning.split())))
        usage = {"prompt_tokens": pt, "completion_tokens": n_out, "total_tokens": pt + n_out}
        timings = {"predicted_per_second": 50.0, "draft_n": 10, "draft_n_accepted": 6}
        if not body.get("stream"):
            msg = {"role": "assistant", "content": content or None, **({"reasoning_content": reasoning} if reasoning else {}),
                   **({"tool_calls": calls} if calls else {})}
            return self.reply(200, {"choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
                                    "usage": usage, "timings": timings})
        srv = self.server
        overlap = False
        with srv.lock:
            if srv.overlap_first and srv.overlap_match(body, prompt):
                srv.matched.append(prompt)
                if not srv.overlapped:
                    srv.overlapped = overlap = True
        if overlap:
            Path(srv.busy_file).write_text("1")
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        pieces = [("reasoning_content", w + " ") for w in reasoning.split()] + [("content", w + " ") for w in content.split()]
        for i, (k, v) in enumerate(pieces or [("content", "")]):
            ev = {"choices": [{"delta": {k: v}, "finish_reason": "stop" if i == len(pieces) - 1 else None}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()); self.wfile.flush()
            time.sleep(0.002)
        if overlap:
            time.sleep(1.5)                       # keep the other request "in flight" while the probe polls
            Path(srv.busy_file).write_text("0")
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': usage, 'timings': timings})}\n\ndata: [DONE]\n\n".encode())

    def answer(self, body, msgs, prompt):
        mode = self.server.mode
        codes = re.findall(r"secret code number \d+ is (\w+)", prompt)
        if codes:
            if mode == "reasoning_only_codes":
                return codes[0], " ".join(codes), None
            return " ".join(codes), "", None
        if body.get("tools") and mode != "no_tools":
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            if not tool_msgs:
                return "", "", [{"id": "call_1", "type": "function",
                                 "function": {"name": "lookup_code", "arguments": json.dumps({"key": "vault"})}}]
            return f"The code is {json.loads(tool_msgs[-1]['content'])['code']}.", "", None
        m = re.search(r"What is (\d+) \* (\d+)\?", prompt)
        if m:
            return str(int(m[1]) * int(m[2])), "multiply the numbers carefully", None
        if "exactly the word OK" in prompt:
            return "OK", "", None
        return " ".join(["token"] * 40), "", None


class MockServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        self.srv.key, self.srv.mode, self.srv.lock = None, "ok", threading.Lock()
        self.srv.active, self.srv.slots = 0, True
        self.srv.matched = []
        self.srv.overlap_match = lambda body, prompt: body.get("max_tokens") == 512 and "LRU" in prompt
        self.srv.busy_file, self.srv.overlap_first, self.srv.overlapped = str(self.tmp / "busy"), False, False
        (self.tmp / "busy").write_text("0")
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.cwd = os.getcwd(); os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self.cwd)
        self.srv.shutdown(); self.srv.server_close()
        shutil.rmtree(self.tmp)

    def cfg(self, **kw):
        c = {"name": "t", "base_url": f"http://127.0.0.1:{self.srv.server_port}", "model": "mock",
             "concurrency": 2, "prefill_lengths": [4000], "temperature": 0.0, **kw}
        p = self.tmp / "cfg.json"
        p.write_text(json.dumps(c))
        return str(p)

    def test_prompts_are_sized_with_the_servers_tokenizer(self):
        r = bench.run(self.cfg(), reps=2)
        self.assertTrue(r["ok"], r)
        self.assertAlmostEqual(r["tokens_per_word"], TOKENS_PER_WORD, delta=0.01)
        self.assertLess(abs(r["prefill_4000_tokens"] - 4000) / 4000, 0.03, r["prefill_4000_tokens"])

    def test_engine_timings_and_spec_acceptance(self):
        r = bench.run(self.cfg(), reps=2, skip_cn=True)
        self.assertEqual((r["c1_engine_decode"], r["spec_accept"]), (50.0, 0.6))

    def test_api_key(self):
        self.srv.key = "s3cret"
        os.environ["MOCK_KEY"] = "s3cret"
        try:
            self.assertTrue(bench.run(self.cfg(api_key_env="MOCK_KEY"), reps=1, skip_cn=True)["ok"])
            os.environ["MOCK_KEY"] = "wrong"
            with self.assertRaises(SystemExit):
                bench.run(self.cfg(api_key_env="MOCK_KEY"), reps=1, skip_cn=True)
            del os.environ["MOCK_KEY"]
            with self.assertRaises(SystemExit):
                bench.run(self.cfg(api_key_env="MOCK_KEY"), reps=1, skip_cn=True)
        finally:
            os.environ.pop("MOCK_KEY", None)

    def test_busy_server_samples_are_retried(self):
        self.srv.overlap_first = True
        probe = ["bash", "-c", f"cat {self.srv.busy_file}"]
        r = bench.run(self.cfg(busy={"probe": probe, "interval_s": 0.2, "max_wait_s": 30}), reps=2, skip_cn=True)
        self.assertTrue(r["ok"], r)
        self.assertGreaterEqual(r["busy_discarded"], 1)
        self.assertEqual(len(r["c1_all"]), 2)
        self.assertNotIn("BUSY", r["flags"])

    def test_a_retried_cold_sample_gets_a_new_prompt(self):
        """A retry must not resend the same prefill prompt: the engine's prefix cache would turn it into a
        ~100x 'prefill' (seen on a real server: 128,678 tok/s over 4,209 tokens)."""
        self.srv.overlap_first = True
        self.srv.overlap_match = lambda body, prompt: body.get("max_tokens") == 1 and "code number 1 is" in prompt
        probe = ["bash", "-c", f"cat {self.srv.busy_file}"]
        r = bench.run(self.cfg(busy={"probe": probe, "interval_s": 0.2, "max_wait_s": 30}), reps=1, skip_cn=True)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["busy_discarded"], 1)
        self.assertEqual(len(self.srv.matched), 2)
        self.assertNotEqual(self.srv.matched[0], self.srv.matched[1])

    def test_inflight_reads_slots_and_metrics(self):
        url = f"http://127.0.0.1:{self.srv.server_port}"
        self.srv.active = 2
        self.assertEqual(inflight.count(url), 2)
        self.srv.slots = False                      # no /slots: falls back to Prometheus /metrics
        self.assertEqual(inflight.count(url), 2)
        self.srv.active = 0

    def test_engine_side_probe_does_not_count_our_own_request(self):
        probe = [sys.executable, str(SCRIPTS / "inflight.py"), f"http://127.0.0.1:{self.srv.server_port}"]
        r = bench.run(self.cfg(busy={"probe": probe, "counts_self": True, "interval_s": 0.05, "max_wait_s": 10}),
                      reps=2, skip_cn=True)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["busy_discarded"], 0)

    def test_retrieval_counts_only_the_answer(self):
        self.srv.mode = "reasoning_only_codes"
        r = bench.run(self.cfg(), long_ctx=3000, reps=1, skip_cn=True)
        self.assertEqual(r["long"]["retrieval"], "1/3")

    def test_gates_pass(self):
        r = bench.gates(self.cfg(context_tokens=6000, gates={"speed_floor": 1}))
        self.assertTrue(r["ok"], json.dumps(r["gates"], indent=1))
        self.assertEqual(set(r["gates"]), {"load", "chat", "reasoning", "tools", "context", "speed"})
        self.assertTrue((self.tmp / "gates.jsonl").exists())

    def test_gates_use_the_busy_guard(self):
        self.srv.overlap_first = True
        self.srv.overlap_match = lambda body, prompt: body.get("max_tokens") == 1024
        probe = ["bash", "-c", f"cat {self.srv.busy_file}"]
        r = bench.gates(self.cfg(context_tokens=6000, gates={"speed_floor": 1},
                                 busy={"probe": probe, "interval_s": 0.2, "max_wait_s": 30}))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["busy_discarded"], 1)

    def test_gates_fail_and_skip(self):
        self.srv.mode = "no_tools"
        r = bench.gates(self.cfg(context_tokens=6000, gates={"skip": ["reasoning"]}))
        self.assertFalse(r["ok"])
        self.assertFalse(r["gates"]["tools"]["ok"])
        self.assertIsNone(r["gates"]["reasoning"]["ok"])
        r = bench.gates(self.cfg(gates={"skip": ["tools"]}))          # no context_tokens: context gate fails
        self.assertFalse(r["gates"]["context"]["ok"])

    def test_show(self):
        bench.run(self.cfg(), reps=1, skip_cn=True)
        out = subprocess.run([sys.executable, str(SCRIPTS / "bench.py"), "show"], capture_output=True, text=True).stdout
        self.assertIn("spec_accept", out)


class QueueTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("flock") or shutil.which("perl"), "needs flock or perl")
    def test_two_queues_never_overlap(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "configs").mkdir()
            (d / "fake.py").write_text("import sys,time\nn=sys.argv[2]\n"
                                       f"open({str(d / 'order')!r},'a').write(f'{{time.time()}} s {{n}}\\n');time.sleep(1)\n"
                                       f"open({str(d / 'order')!r},'a').write(f'{{time.time()}} e {{n}}\\n')\n")
            env = {**os.environ, "BENCH": str(d / "fake.py"), "QUEUE_LOCK": str(d / "lock")}
            q = str(SCRIPTS / "queue.sh")
            a = subprocess.Popen(["bash", q, "a1", "a2"], cwd=d, env=env, stdout=subprocess.DEVNULL)
            time.sleep(0.3)
            subprocess.run(["bash", q, "b"], cwd=d, env=env, stdout=subprocess.DEVNULL, check=True)
            a.wait(30)
            events = [l.split() for l in sorted((d / "order").read_text().splitlines(), key=lambda l: float(l.split()[0]))]
            kinds = [k for _, k, _ in events]
            self.assertEqual(kinds, ["s", "e"] * 3, events)
        finally:
            shutil.rmtree(d)


class CeilingTest(unittest.TestCase):
    def test_example(self):
        out = subprocess.run([sys.executable, str(SCRIPTS / "ceiling.py"), str(SKILL / "examples" / "ceiling-ornith-b390.json")],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn("Decode ceiling", out)
        self.assertIn("Prefill ceiling", out)


if __name__ == "__main__":
    unittest.main()
