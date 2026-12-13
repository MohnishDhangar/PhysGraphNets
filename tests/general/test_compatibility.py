import pytest

from physgraph.general.compatibility import _sha


def test_explicit_revision():
    for revision in ("HEAD", "../old", "-h", "cb5828d"):
        with pytest.raises(ValueError):
            _sha(revision)
