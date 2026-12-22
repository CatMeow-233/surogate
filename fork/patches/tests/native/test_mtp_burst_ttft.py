"""The burst-TTFT client of the T86 card check (fork/patches/bench/mtp_burst_ttft.py), against a local fake server.

The client sends simultaneous streamed chat completions and reports per-burst maximum TTFT. A request that fails
(here an HTTP 429 the fake server gives one request) must not abort the run: it is recorded with its error, its
burst is left out of the statistics, the run exits 2, and --out is still written. `diff` keeps failed requests apart
from differing texts. No GPU and no engine: the server is a standard-library HTTP server on 127.0.0.1.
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
CLIENT = REPO / "fork/patches/bench/mtp_burst_ttft.py"


@pytest.fixture(scope="module")
def client():
    spec = importlib.util.spec_from_file_location("mtp_burst_ttft", CLIENT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Handler(BaseHTTPRequestHandler):
    refuse = "Request 0-1."  # the prompt prefix the server answers with 429

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = b"surogate_packed_prefill_rounds_total 3\nsurogate_packed_prefill_prompts_total 7\n"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = request["messages"][0]["content"]
        if self.refuse and text.startswith(self.refuse):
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
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    Handler.refuse = "Request 0-1."


def args(url, out, bursts=2):
    return argparse.Namespace(url=url, model="bench", burst=3, bursts=bursts, prompt_words=5, max_tokens=4,
                              gap=0.0, timeout=10.0, out=str(out))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_failed_request_is_recorded_not_raised(client, server, tmp_path, capsys):
    out = tmp_path / "run.jsonl"
    assert client.run(args(server, out)) == 2
    printed = capsys.readouterr().out
    assert "x 1 complete bursts" in printed
    assert "1 failed requests in 1 of 2 bursts" in printed and "HTTPError" in printed
    rows = records(out)
    assert len(rows) == 6
    failed = [r for r in rows if "error" in r]
    assert [(r["burst"], r["index"]) for r in failed] == [(0, 1)]
    assert all("ttft" in r and r["text"].startswith("echo Request") for r in rows if "error" not in r)


def test_a_clean_run_exits_zero(client, server, tmp_path, capsys):
    Handler.refuse = ""
    out = tmp_path / "clean.jsonl"
    assert client.run(args(server, out)) == 0
    assert "x 2 complete bursts" in capsys.readouterr().out
    assert len(records(out)) == 6 and all("error" not in r for r in records(out))


def test_every_burst_failing_still_writes_and_exits_two(client, server, tmp_path, capsys):
    Handler.refuse = "Request"
    out = tmp_path / "failed.jsonl"
    assert client.run(args(server, out, bursts=1)) == 2
    assert "no burst completed" in capsys.readouterr().out
    assert len(records(out)) == 3


def test_diff_keeps_failures_apart(client, tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in [
        {"burst": 0, "index": 0, "ttft": 0.1, "text": "x"},
        {"burst": 0, "index": 1, "ttft": 0.1, "text": "y"}]) + "\n", encoding="utf-8")
    b.write_text("\n".join(json.dumps(r) for r in [
        {"burst": 0, "index": 0, "ttft": 0.1, "text": "x"},
        {"burst": 0, "index": 1, "error": "HTTPError: 429"}]) + "\n", encoding="utf-8")
    assert client.diff(str(a), str(b)) == 1
    printed = capsys.readouterr().out
    assert "0 of 1 texts differ" in printed and "1 requests failed" in printed
    assert client.diff(str(a), str(a)) == 0
