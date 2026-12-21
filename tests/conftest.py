import pytest
from model_registry import registry


@pytest.fixture(autouse=True)
def _offline_catalog_head(monkeypatch):
    """Publish tests use made-up revisions, so they skip the GitHub head check unless they test it."""
    monkeypatch.setattr(registry, "require_catalog_head", lambda branch, git_sha, branch_head=None: None)
