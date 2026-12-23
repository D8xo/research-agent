"""Exercise the MiniLM adapter without opening assets or starting an encoder."""

import json
from unittest.mock import Mock, call

import numpy as np
import pytest

from benchmarks import minilm

FIRST = [1.0] + [0.0] * 383
SECOND = [0.0, -1.0] + [0.0] * 382


@pytest.fixture
def encoder(monkeypatch):
    verify = Mock()
    run = Mock()
    monkeypatch.setattr(minilm, "verify_installation", verify)
    monkeypatch.setattr(minilm, "_run", run)
    return verify, run


def test_batch_order_dimensions_dtype_and_peak_across_calls(encoder):
    verify, run = encoder
    run.side_effect = [
        (json.dumps([FIRST, SECOND]).encode(), 128),
        (json.dumps([SECOND]).encode(), 96),
        (json.dumps([FIRST] * 20).encode(), 256),
    ]
    mini = minilm.MiniLM()
    batch = mini(["First passage", "Second passage"])
    assert batch.shape == (2, 384) and batch.dtype == np.float32
    np.testing.assert_array_equal(batch, [FIRST, SECOND])
    np.testing.assert_array_equal(mini(["Query"]), [SECOND])
    assert mini.peak_bytes == 128
    longest = ["x" * 500] * 20
    assert mini(longest).shape == (20, 384)
    assert mini.peak_bytes == 256
    verify.assert_called_once_with()
    assert run.call_args_list == [
        call("First passage\nSecond passage"), call("Query"), call("\n".join(longest)),
    ]


def test_missing_or_changed_assets_prevent_inference(encoder):
    verify, run = encoder
    verify.side_effect = ValueError("Asset mismatch")
    with pytest.raises(ValueError):
        minilm.MiniLM()
    run.assert_not_called()


@pytest.mark.parametrize("texts", [
    [], ["x"] * 21, [""], ["ok", "  "], ["two\nlines"], ["a\x00b"], ["x" * 501],
    ["ok", 1], "not a list",
])
def test_invalid_inputs_never_start_an_encoder(encoder, texts):
    _, run = encoder
    mini = minilm.MiniLM()
    with pytest.raises(ValueError):
        mini(texts)
    run.assert_not_called()


@pytest.mark.parametrize("output", [
    b"not JSON", b" " * 256_001 + json.dumps([FIRST]).encode(),
    json.dumps(FIRST).encode(), json.dumps([FIRST[:-1]]).encode(),
    json.dumps([FIRST, SECOND]).encode(), json.dumps([[float("nan")] + FIRST[1:]]).encode(),
    json.dumps([[0] * 384]).encode(), json.dumps([[2] + FIRST[1:]]).encode(),
], ids=["syntax", "oversize", "flat", "width", "rows", "nan", "zero", "not-normalized"])
def test_invalid_encoder_output_is_rejected(encoder, output):
    _, run = encoder
    run.return_value = (output, 128)
    mini = minilm.MiniLM()
    with pytest.raises(ValueError):
        mini(["Query"])


@pytest.mark.parametrize("failure", ["timeout", "exit", None])
def test_process_is_local_bounded_and_failures_hide_output(monkeypatch, failure):
    process = Mock()
    process._handle = 11
    process.returncode = 1 if failure == "exit" else 0
    process.communicate.return_value = (b"private", None)
    if failure == "timeout":
        process.communicate.side_effect = [
            minilm.subprocess.TimeoutExpired("private", 30), (b"private", None)
        ]
    wrapper = Mock()
    wrapper.__enter__ = Mock(return_value=process)
    wrapper.__exit__ = Mock(return_value=False)
    start = Mock(return_value=wrapper)
    monkeypatch.setattr(minilm.subprocess, "Popen", start)
    monkeypatch.setattr(minilm.subprocess, "CREATE_NO_WINDOW", 1, raising=False)
    monkeypatch.setenv("SystemRoot", "Windows")
    monkeypatch.setenv("TEST_PRIVATE_VALUE", "private")
    monkeypatch.setattr(minilm, "_peak_bytes", lambda handle: 123 if handle == 11 else 0)

    if failure:
        with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError) as error:
            minilm._run("example")
        assert "private" not in str(error.value)
        if failure == "timeout":
            process.kill.assert_called_once()
    else:
        assert minilm._run("example") == (b"private", 123)
    assert process.communicate.call_args_list[0] == call(timeout=30)
    args, kwargs = start.call_args
    command = args[0]
    assert command[:4] == [str(minilm.EXE), "--offline", "--model", str(minilm.MODEL)]
    assert command[-2:] == ["--prompt", "example"] and "--no-escape" in command
    assert kwargs["executable"] == command[0] and kwargs["shell"] is False
    assert kwargs["cwd"] == minilm.RUNTIME
    assert "TEST_PRIVATE_VALUE" not in kwargs["env"]
