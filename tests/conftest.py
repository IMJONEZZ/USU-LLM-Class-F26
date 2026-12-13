"""Make the repository's ``src`` modules importable during tests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def test_workspace() -> Path:
    """Return the existing tests folder for writable test fixture files.

    Keeping fixture files directly in this directory avoids pytest's temp
    directory cleanup, which can fail under restricted Windows ACLs.
    """
    return Path(__file__).resolve().parent
