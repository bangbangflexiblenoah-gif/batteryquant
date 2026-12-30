"""Verify the checked-in explorer on both Windows and Git line endings."""

from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"], ids=["git", "windows"])
def test_public_explorer_is_reproducible(tmp_path, eol):
    for name in ("run_info.json", "backtest.csv", "errors.csv",
                 "wind_value.csv", "replay_2026-01-01.csv"):
        original = (ROOT / "results" / "GB" / name).read_bytes()
        (tmp_path / name).write_bytes(original.replace(b"\r\n", b"\n").replace(b"\n", eol))
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "wind_value.py"),
         "--results", str(tmp_path), "--check"],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
