"""Quitting must be prompt even while a job is deep inside native code."""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
import urllib.request

import pytest

APP = textwrap.dedent("""
    import sys, threading, time
    from pathlib import Path
    import mediaking.engine as engine
    from mediaking.server import serve_app

    home, port = Path(sys.argv[1]), int(sys.argv[2])
    def stuck(self, folders, **kwargs):
        print("BUSY", flush=True)
        t = threading.Thread(target=time.sleep, args=(25,), daemon=False)   # like a native pool: exit waits
        t.start(); t.join()
        kwargs["checkpoint"]()
        return {"totals": {}}
    engine.MediaEngine.index = stuck
    serve_app(db_path=home / "index.db", port=port)
""")


def _post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read())


def test_quit_during_a_busy_job_is_prompt_and_resumable(tmp_path):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    photos = tmp_path / "photos"
    photos.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", APP, str(tmp_path), str(port)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 30
        while True:
            try:
                _post(port, "/api/index", {"folders": [str(photos)]})
                break
            except OSError:
                assert time.time() < deadline
                time.sleep(0.2)
        while b"BUSY" not in proc.stdout.readline():
            assert time.time() < deadline
        start = time.time()
        _post(port, "/api/shutdown", {"force": True})
        assert proc.wait(timeout=15) == 0
        assert time.time() - start < 8
    finally:
        if proc.poll() is None:
            proc.kill()
    assert not (tmp_path / "instance.json").exists()

    from mediaking.service import MediaService

    service = MediaService(tmp_path / "index.db")
    assert service.current_job()["state"] == "paused"
    service.close()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process teardown")
def test_ending_the_process_skips_slow_library_shutdown():
    """onnxruntime busy in another thread made the normal Windows exit take seconds to minutes."""
    code = textwrap.dedent("""
        import threading, time
        import numpy as np, onnx, onnxruntime as ort
        from onnx import TensorProto as T, helper as h
        from mediaking.proc import end_process
        w = h.make_tensor("w", T.FLOAT, [64, 3, 7, 7], np.random.rand(64 * 3 * 49).astype("f"))
        g = h.make_graph([h.make_node("Conv", ["x", "w"], ["y"])], "g",
                         [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 640, 640])],
                         [h.make_tensor_value_info("y", T.FLOAT, None)], [w])
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)]); m.ir_version = 8
        s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
        x = np.random.rand(1, 3, 640, 640).astype("f")
        def busy():
            while True: s.run(None, {"x": x})
        threading.Thread(target=busy).start()
        time.sleep(1)
        print("END", flush=True)
        end_process()
    """)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert b"END" in proc.stdout.readline()
    start = time.time()
    assert proc.wait(timeout=20) == 0
    assert time.time() - start < 1
