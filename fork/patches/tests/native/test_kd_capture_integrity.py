"""T71. Malformed API spans must never become duplicate positive-mass id 0 entries."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from surogate.distill import capture
from surogate.distill.sidecar import SidecarWriter, read_sidecar, validate_sidecar

HASH = "0123456789abcdef"


@pytest.fixture
def shard(tmp_path):
    path = tmp_path / "train.bin"
    header = np.zeros(256, dtype="<i4")
    header[:2] = np.frombuffer(b"BIN.TOK\n", dtype="<i4")
    header[2:8] = (3, 4, 16, 100, 0, 0)
    with path.open("wb") as f:
        header.tofile(f)
        np.arange(16, dtype="<i4").tofile(f)
        np.arange(16, dtype="<i4").tofile(f)
    return str(path)


def run_api(shard, monkeypatch, change):
    def fetch(client, model, prompt, k, retry_backoff):
        entries = [None] + [{"0": {"logprob": -1}, "101": {"logprob": -2}} for _ in prompt[1:]]
        if prompt[0] == 8:
            change(entries)
        return entries

    monkeypatch.setattr(capture, "_post_prompt_logprobs", fetch)
    capture.capture_shard_api(SimpleNamespace(base_url="mock"), "teacher", shard, shard + ".kd", 2, 8, 1, HASH)


@pytest.mark.parametrize("change", [
    lambda a: a.pop(),
    lambda a: a.append(a[1]),
    lambda a: a.__setitem__(0, a[1]),
    lambda a: a.__setitem__(3, None),
    lambda a: a.__setitem__(3, {}),
    lambda a: a[3].update({"00": {"logprob": -1}}),
    lambda a: a[3]["0"].update(logprob=float("nan")),
])
def test_bad_second_window_never_replaces_good_file(shard, monkeypatch, change):
    run_api(shard, monkeypatch, lambda a: None)
    out = Path(shard + ".kd")
    good = out.read_bytes()
    validate_sidecar(str(out), shard, sequence_len=8)
    _, ids, lp = read_sidecar(str(out))
    assert ids[0].tolist() == [0, 0] and np.isneginf(lp[0, 1])
    with pytest.raises(RuntimeError, match="prompt_logprobs"):
        run_api(shard, monkeypatch, change)
    assert out.read_bytes() == good
    assert sorted(p.name for p in out.parent.iterdir()) == ["train.bin", "train.bin.kd"]


@pytest.mark.parametrize("bad", [0, 7, 14])
def test_reject_existing_corrupt_teacher_rows(shard, bad):
    ids = np.tile(np.array([0, 1], np.uint32), (16, 1))
    scores = np.full((16, 2), -1.0)
    ids[[bad, 15]] = 0
    scores[[bad, 15]] = 0
    with SidecarWriter(shard + ".kd", 16, 2, 100, HASH) as writer:
        writer.write_rows(ids, scores)
    with pytest.raises(ValueError, match=f"row {bad}\\."):
        validate_sidecar(shard + ".kd", shard, sequence_len=8)
