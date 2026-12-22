import pytest
from model_registry import registry

# These tests publish a made-up revision as the develop head. Every other test runs the real head check, so a
# new publish test on develop must name its head here or pass publish_catalog a branch_head.
DEVELOP_HEADS = {
    "test_approved_onnx_catalog_and_manual_benchmark_use_the_same_fingerprint": "b" * 40,
    "test_native_deployment_publish_package_and_retrieve_without_archiving": "b" * 40,
    "test_publish_catalog_keys_bind_dispatch_specific_documentation_receipts": "a" * 40,
    "test_publish_catalog_reads_current_catalog_after_documentation": "a" * 40,
}


@pytest.fixture(autouse=True)
def _offline_develop_head(request, monkeypatch):
    head = DEVELOP_HEADS.get(request.node.originalname)
    if head:
        monkeypatch.setattr(registry, "remote_branch_head", lambda branch: head)
