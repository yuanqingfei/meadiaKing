"""Options for starting helper programs (ffmpeg / ffprobe) from the windowed app."""
from __future__ import annotations

import os
import subprocess
import sys

# Without this flag Windows opens a console window for every video that is probed or sampled.
HIDDEN = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


def end_process() -> None:
    """End this process now, without running any library's shutdown code.

    On Windows ``os._exit`` still calls every loaded DLL's detach routine after killing the threads
    those DLLs wait for. With ONNX Runtime busy and WebView2 / .NET loaded that took 2 s on a clean
    machine, and a user saw the process stay for minutes after "Yes". TerminateProcess skips it.
    """
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)
    os._exit(0)
