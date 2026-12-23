from __future__ import annotations

import importlib.util
from pathlib import Path

from mediaking import __version__

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts" / "check_release.py")
check_release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_release)


def test_version_is_the_same_everywhere():
    assert check_release.problems() == []


def test_tag_on_other_code_or_without_notes_is_refused(tmp_path):
    for name in check_release.PLACES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text((ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")
    tag = f"v{__version__}"
    assert "发布说明" in check_release.problems(tag, tmp_path)[0]
    (tmp_path / "docs/releases").mkdir(parents=True)
    (tmp_path / f"docs/releases/{tag}.md").write_text("x")
    (tmp_path / "docs/releases/v99.1.md").write_text("x")
    assert check_release.problems(tag, tmp_path) == []
    assert "旧提交" in check_release.problems("v99.1", tmp_path)[0]      # what happened with v0.7.1
    (tmp_path / "pyproject.toml").write_text('version = "0.1"\n')
    assert "不一致" in check_release.problems(tag, tmp_path)[0]


def test_release_workflow_runs_the_check_first():
    text = (ROOT / ".github/workflows/build-desktop.yml").read_text(encoding="utf-8")
    assert text.index("check_release.py") < text.index("export_onnx.py")
    assert text == (ROOT / "packaging/build-desktop.workflow.yml").read_text(encoding="utf-8")
