"""The group-wave client of the T124 card check (fork/patches/bench/serve_group_prefill.py), against a fake server.

The client sends waves of groups whose members share a prompt and reports the wave time, TTFT and the /metrics
deltas of prefill tokens and shared-prefix hits. A failed request (an HTTP 429 the fake server gives one member)
is recorded, its wave is left out, the run exits 2 and --out is still written; --stagger-ms spaces a group's sends.
No GPU and no engine.
"""

import argparse
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
CLIENT = REPO / "fork/patches/bench/serve_group_prefill.py"


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("serve_group_prefill", CLIENT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Handler(BaseHTTPRequestHandler):
    refuse_seed = -1  # the request seed answered with 429
    gets = 0
    prompts: list = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        with Handler.lock:
            Handler.gets += 1
            n = Handler.gets
        body = (f"surogate_prefill_tokens_total{{model=\"bench\"}} {1000 * n}\n"
                f"surogate_prefix_cache_hit_tokens_total{{model=\"bench\",tier=\"gpu\"}} 5\n"
                f"surogate_prefix_cache_hit_tokens_total{{model=\"bench\",tier=\"shared_prefix\"}} {960 * n}\n"
                f"surogate_kv_preemptions_total 0\n").encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = request["messages"][0]["content"]
        with Handler.lock:
            Handler.prompts.append(text)
        if request.get("seed") == self.refuse_seed:
            self.send_response(429)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("echo ", text.split(".")[0]):
            chunk = {"choices": [{"delta": {"content": piece}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture()
def server():
    Handler.gets = 0
    Handler.prompts = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    Handler.refuse_seed = -1


def args(url, out, waves=2, temperature=0.0, stagger_ms=0.0):
    return argparse.Namespace(url=url, model="bench", groups=3, members=4, prompt_words=6, max_tokens=4,
                              temperature=temperature, waves=waves, gap=0.0, timeout=10.0, out=str(out),
                              stagger_ms=stagger_ms)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_members_share_a_prompt_groups_do_not(client, server, tmp_path, capsys):
    out = tmp_path / "run.jsonl"
    assert client.run(args(server, out)) == 0
    printed = capsys.readouterr().out
    assert "waves 2 of 3 x 4" in printed
    assert "prefill_tokens_total: +1000" in printed
    assert "shared_prefix_hit_tokens: +960" in printed  # the tier label is selected, not summed with gpu
    prompts = Handler.prompts
    assert len(prompts) == 2 * 3 * 4
    assert len(set(prompts)) == 2 * 3  # one prompt per group and wave
    assert len(records(out)) == 24


def test_a_failed_request_is_recorded_not_raised(client, server, tmp_path, capsys):
    Handler.refuse_seed = 0 * 1_000_003 + 1 * 1009 + 2  # wave 0, group 1, member 2
    out = tmp_path / "run.jsonl"
    assert client.run(args(server, out, temperature=1.0)) == 2
    printed = capsys.readouterr().out
    assert "waves 1 of 3 x 4" in printed and "1 failed requests" in printed
    failed = [r for r in records(out) if "error" in r]
    assert [(r["wave"], r["group"], r["member"]) for r in failed] == [(0, 1, 2)]


def test_diff(client, tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in [
        {"wave": 0, "group": 0, "member": 0, "ttft": 0.1, "text": "x"},
        {"wave": 0, "group": 0, "member": 1, "ttft": 0.1, "text": "y"}]) + "\n", encoding="utf-8")
    b.write_text("\n".join(json.dumps(r) for r in [
        {"wave": 0, "group": 0, "member": 0, "ttft": 0.1, "text": "z"},
        {"wave": 0, "group": 0, "member": 1, "error": "HTTPError: 429"}]) + "\n", encoding="utf-8")
    assert client.diff(str(a), str(b)) == 1
    printed = capsys.readouterr().out
    assert "1 of 1 texts differ" in printed and "1 requests failed" in printed
    assert client.diff(str(a), str(a)) == 0


def test_stagger_sends_members_one_after_another(client, server, tmp_path, monkeypatch):
    sends = []
    real = client.one

    def spy(*a):
        result = a[8]
        real(*a)
        sends.append((a[2].split(".")[0], a[9], result["sent"]))

    monkeypatch.setattr(client, "one", spy)
    out = tmp_path / "run.jsonl"
    assert client.run(args(server, out, waves=1, stagger_ms=40.0)) == 0
    by_group = {}
    for group, delay, sent in sends:
        by_group.setdefault(group, []).append((delay, sent))
    assert len(by_group) == 3
    for members in by_group.values():
        members.sort()
        assert [round(d, 3) for d, _ in members] == [0.0, 0.04, 0.08, 0.12]
        assert members[-1][1] - members[0][1] >= 0.11  # the last member is sent about 120 ms after the first
