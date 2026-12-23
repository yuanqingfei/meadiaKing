"""Options for starting helper programs (ffmpeg / ffprobe) from the windowed app."""
from __future__ import annotations

import subprocess

# Without this flag Windows opens a console window for every video that is probed or sampled.
HIDDEN = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
