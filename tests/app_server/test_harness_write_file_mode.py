from __future__ import annotations

import os
import stat

import pytest

sandbox_helper = pytest.importorskip(
    "mistralai_vibe_local_harness.vibe._sandbox_helper"
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX modes")


def test_new_file_gets_umask_default(tmp_path) -> None:
    previous = os.umask(0o022)
    try:
        target = tmp_path / "new.txt"
        sandbox_helper.write_file(target, "hello")

        assert stat.S_IMODE(target.stat().st_mode) == 0o644
    finally:
        os.umask(previous)


def test_new_file_respects_restrictive_umask(tmp_path) -> None:
    previous = os.umask(0o077)
    try:
        target = tmp_path / "new.txt"
        sandbox_helper.write_file(target, "hello")

        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    finally:
        os.umask(previous)


def test_overwrite_keeps_existing_mode(tmp_path) -> None:
    target = tmp_path / "existing.txt"
    target.write_text("old", encoding="utf-8")
    target.chmod(0o640)

    sandbox_helper.write_file(target, "new")

    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert target.read_text(encoding="utf-8") == "new"
