#!/usr/bin/env python3
"""Stop a release whose tag does not match the code it was put on.

    python scripts/check_release.py v0.8      # before tagging, and first step of the release build
    python scripts/check_release.py           # only check that the version is the same everywhere
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACES = {
    "mediaking/__init__.py": r'^__version__ = "([^"]+)"',
    "pyproject.toml": r'^version = "([^"]+)"',
    "packaging/windows/mediaking.iss": r'^\s*#define MyAppVersion "([^"]+)"',
}


def problems(tag: str | None = None, root: Path = ROOT) -> list[str]:
    found = {}
    for name, pattern in PLACES.items():
        match = re.search(pattern, (root / name).read_text(encoding="utf-8"), re.M)
        found[name] = match[1] if match else None
    version = found["mediaking/__init__.py"]
    errors = []
    if version is None or len(set(found.values())) != 1:
        errors.append("版本号不一致：" + "，".join(f"{k}={v}" for k, v in found.items()))
    if tag:
        if tag != f"v{version}":
            errors.append(f"标签是 {tag}，但这份代码的版本是 {version}。"
                          "标签可能打在了旧提交上：请确认 PR 已合并，再把标签打到合并后的提交。")
        if not (root / "docs" / "releases" / f"{tag}.md").is_file():
            errors.append(f"缺少发布说明 docs/releases/{tag}.md")
    return errors


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    tag = sys.argv[1].strip() if len(sys.argv) > 1 else ""
    errors = problems(tag or None)
    for error in errors:
        print(f"::error::{error}")
    if not errors:
        print(f"OK {tag or '(no tag)'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
