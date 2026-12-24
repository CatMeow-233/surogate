"""The serve comparison clients (ledger T66-T68, T78, T127, T128) against a server that thinks before it answers.

A Qwen template thinks by default, and the server returns that part as `reasoning_content`, apart from `content`. A
client that reads only `content` compares two empty strings when a short reply never leaves the reasoning, and divides
all tokens by the time of the answer alone. The stub below streams (or returns) reasoning first. No GPU, no engine.
"""

import http.server
import json
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
BENCH = REPO / "fork/patches/bench"


@contextmanager
def server(reasoning, answer, pause=0.0):
    """Chat completions: `reasoning(body)` and `answer(body)` give the pieces, one token each."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            thoughts, words = reasoning(body), answer(body)
            usage = {"completion_tokens": len(thoughts) + len(words)}
            self.send_response(200)
            self.end_headers()
            if not body.get("stream"):
                message = {"role": "assistant", "content": "".join(words)}
                if thoughts:
                    message["reasoning_content"] = "".join(thoughts)
                choice = {"message": message, "finish_reason": "length"}
                self.wfile.write(json.dumps({"choices": [choice], "usage": usage}).encode())
                return
            for name, pieces in (("reasoning_content", thoughts), ("content", words)):
                for piece in pieces:
                    self.event({"choices": [{"delta": {name: piece}, "finish_reason": None}]})
                    time.sleep(pause)
            self.event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            self.event({"choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")

        def event(self, payload):
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        def log_message(self, *args):
            pass

    class Server(http.server.ThreadingHTTPServer):
        request_queue_size = 128  # the clients open 32 connections at once; the default backlog of 5 resets some

    httpd = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", seen
    finally:
        httpd.shutdown()
        httpd.server_close()


def tool(name, *args):
    return subprocess.run(
        [sys.executable, "-I", str(BENCH / name), *map(str, args)], capture_output=True, text=True, timeout=120
    )


def capture(name, tmp_path, label, reasoning, answer, *args):
    out = tmp_path / f"{label}.jsonl"
    with server(reasoning, answer) as (url, seen):
        r = tool(name, "run", "--url", url, "--model", "m", "--out", out, *args)
    return r, out, seen


def nothing(body):
    return []


def words(*pieces):
    return lambda body: list(pieces)


DIFFS = ["serve_greedy_diff.py", "serve_sampled_diff.py"]


@pytest.mark.parametrize("name", DIFFS)
def test_a_difference_inside_the_reasoning_is_found(tmp_path, name):
    """Every token went to reasoning: content is empty on both sides, the outputs still differ."""
    a = capture(name, tmp_path, "a", words("one ", "two"), nothing, "--repeat", 1)
    b = capture(name, tmp_path, "b", words("one ", "TWO"), nothing, "--repeat", 1)
    assert a[0].returncode == b[0].returncode == 0, a[0].stdout + a[0].stderr
    r = tool(name, "diff", a[1], b[1])
    assert r.returncode == 1 and "nothing was compared" not in r.stdout, r.stdout
    assert tool(name, "diff", a[1], a[1]).returncode == 0


@pytest.mark.parametrize("name", DIFFS)
def test_the_answer_is_compared_as_well(tmp_path, name):
    a = capture(name, tmp_path, "a", words("same"), words("x"), "--repeat", 1)
    b = capture(name, tmp_path, "b", words("same"), words("y"), "--repeat", 1)
    assert tool(name, "diff", a[1], b[1]).returncode == 1


@pytest.mark.parametrize("name", DIFFS)
def test_empty_runs_do_not_count_as_identical(tmp_path, name):
    r, out, _ = capture(name, tmp_path, "a", nothing, nothing, "--repeat", 1)
    assert r.returncode == 1 and "nothing to compare" in r.stdout
    r = tool(name, "diff", out, out)
    assert r.returncode == 1 and "nothing was compared" in r.stdout


def test_penalties_only_sends_sampled_rows_that_read_the_counts(tmp_path):
    """T67 pools the token counts; a greedy row never reads them (sampling.cuh), a sampled row with a penalty does."""
    r, _, seen = capture("serve_sampled_diff.py", tmp_path, "a", nothing, words("x"), "--repeat", 1, "--penalties-only")
    assert r.returncode == 0, r.stdout + r.stderr
    names = ("presence_penalty", "frequency_penalty", "repetition_penalty")
    assert len(seen) >= 24
    assert all(b["temperature"] > 0 and "seed" in b and any(n in b for n in names) for b in seen)
    alone = [{n for n in names if n in b} for b in seen]
    assert all({n} in alone for n in names)  # each penalty by itself
    assert {b["top_k"] for b in seen} >= {20, -1}  # the narrow and the wide sampler routes


def test_lookup_rate_covers_the_reasoning_it_counts(tmp_path):
    pause, thoughts, answer = 0.002, ["t "] * 150, ["w "] * 10
    out = tmp_path / "a.jsonl"
    with server(lambda b: thoughts, lambda b: answer, pause) as (url, _):
        r = tool("serve_lookup_draft.py", "run", "--url", url, "--model", "m", "--out", out, "--per-kind", 1)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {row["key"].split(":")[0] for row in rows} == {"rewrite", "extract", "prose"}
    for row in rows:
        assert row["tokens"] == 160 and row["reasoning"] == "".join(thoughts) and row["text"] == "".join(answer)
        assert row["decode_tok_s"] <= 1 / pause  # one token a pause; the answer's time alone would give 16 times that
    assert "replies hold reasoning: start the server with --no-thinking" in r.stdout


def test_lookup_run_fails_when_a_kind_cannot_be_timed(tmp_path):
    out = tmp_path / "a.jsonl"
    with server(nothing, words("x")) as (url, _):
        r = tool("serve_lookup_draft.py", "run", "--url", url, "--model", "m", "--out", out, "--per-kind", 1)
    assert r.returncode == 1 and "could be timed" in r.stderr


def test_the_card_and_the_document_time_copying_without_thinking():
    import tomllib

    catalog = tomllib.loads((REPO / "fork/card/experiments.toml").read_text(encoding="utf-8"))
    assert "--no-thinking" in catalog["workload"]["serve-lookup"]["server"]
    doc = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    assert "surogate serve <model> --no-thinking --spec mtp --draft-tokens $d" in doc
    sampled = [e for e in catalog["experiment"] if e["topic"] == "T67" and e["workload"] == "serve-sampled"]
    assert sampled and all("--batch-invariant" in e["args"] for e in sampled)
