"""Bounded CPU-only MiniLM inference for the offline development comparison."""

import ctypes
import json
import os
import subprocess

import numpy as np

from .embedding_setup import EXE, MODEL, RUNTIME, verify_installation


class _MemoryCounters(ctypes.Structure):
    # PROCESS_MEMORY_COUNTERS has eight SIZE_T fields starting at PeakWorkingSetSize.
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("page_faults", ctypes.c_uint32),
        ("peak_working_set", ctypes.c_size_t),
        ("other", ctypes.c_size_t * 7),
    ]


def _peak_bytes(handle: int) -> int:
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    read = ctypes.WinDLL("kernel32", use_last_error=True).K32GetProcessMemoryInfo
    read.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_uint32]
    read.restype = ctypes.c_int
    if not read(handle, ctypes.byref(counters), counters.cb) or not counters.peak_working_set:
        raise OSError("Unable to measure the encoder's peak working set.")
    return counters.peak_working_set


def _run(prompt: str) -> tuple[bytes, int]:
    home = str(RUNTIME.parent)
    env = {
        key: home for key in (
            "HOME", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
            "XDG_CACHE_HOME", "LLAMA_CACHE",
        )
    }
    env.update(
        SystemRoot=os.environ["SystemRoot"], WINDIR=os.environ["SystemRoot"],
        PATH=str(RUNTIME), MKL_THREADING_LAYER="SEQUENTIAL", MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="4", OMP_WAIT_POLICY="PASSIVE",
    )
    args = [
        str(EXE), "--offline", "--model", str(MODEL), "--no-escape", "--no-warmup",
        "--pooling", "mean", "--embd-output-format", "array", "--embd-normalize", "2",
        "--threads", "4", "--threads-batch", "4", "--poll", "0", "--ctx-size", "512",
        "--batch-size", "512", "--ubatch-size", "512", "--prompt", prompt,
    ]
    with subprocess.Popen(
        args, executable=str(EXE), cwd=RUNTIME, env=env, shell=False,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as process:
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise TimeoutError("Local embedding run timed out.") from None
        if process.returncode:
            raise RuntimeError("Local embedding run failed.")
        # CPython retains the Windows process handle until the Popen is released.
        return output, _peak_bytes(int(process._handle))


class MiniLM:
    """Verify once per comparison. Never download assets during measurement."""

    def __init__(self):
        verify_installation()
        self.peak_bytes = 0

    def __call__(self, texts: list[str]) -> np.ndarray:
        if not isinstance(texts, list) or not 1 <= len(texts) <= 20 or any(
            not isinstance(t, str) or not t.strip() or not t.isprintable() or len(t) > 500
            for t in texts
        ):
            raise ValueError("Expected 1 to 20 short, single-line inputs.")
        output, peak = _run("\n".join(texts))
        self.peak_bytes = max(self.peak_bytes, peak)
        try:
            if len(output) > 256_000:
                raise ValueError
            vectors = np.asarray(json.loads(output), dtype=np.float32)
            if vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all():
                raise ValueError
            if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
                raise ValueError
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise ValueError("Expected one normalized MiniLM vector per input.") from None
        return vectors
