import multiprocessing
import os
import sys
from pathlib import Path

import pytest

from mloda.core.core.cfw_manager import leave_parent_working_directory


def test_leave_parent_working_directory_moves_out_of_cwd_and_absolutizes_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    monkeypatch.setattr(sys, "path", [".", ""])
    expected_path = [os.path.abspath("."), os.path.abspath("")]

    leave_parent_working_directory()

    assert os.getcwd() != str(tmp_path)
    assert sys.path == expected_path


@pytest.mark.parametrize(("os_name", "parent"), [("posix", object()), ("nt", None)])
def test_leave_parent_working_directory_is_noop_unless_windows_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, os_name: str, parent: object
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "name", os_name)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: parent)
    monkeypatch.setattr(sys, "path", [".", ""])

    leave_parent_working_directory()

    assert os.getcwd() == str(tmp_path)
    assert sys.path == [".", ""]
