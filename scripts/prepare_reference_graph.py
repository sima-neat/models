"""Fetch the verified ONNX input for a manual baseline run, without creating a compile plan."""

import os
import sys
from pathlib import Path

from model_registry.conversion import conversion_fingerprint, fetch_conversion, select_conversion
from model_registry.fetch import Fetcher
from model_registry.model import load_and_validate_model
from model_registry.registry_http import read_registry_json_authenticated


def main(model_dir: Path, output: Path) -> None:
    model = load_and_validate_model(model_dir)
    source = model["components"][0]["source"]
    cache = output.parent / "sources"
    if source["type"] == "conversion":
        if not os.environ.get("REGISTRY_READ_API_URL"):
            raise SystemExit("Set VULCAN_ARTIFACT_REGISTRY_PUBLIC_READ_URL to read verified conversions")
        fingerprint = conversion_fingerprint(model_dir.resolve().parents[1], model)
        selection = select_conversion(
            read_registry_json_authenticated, os.environ["REGISTRY_READ_API_URL"], model["id"], fingerprint
        )
        graph, _, digest, _ = fetch_conversion(selection, cache)
        print(f"Conversion run {selection['run_id']} ({fingerprint})")
    else:
        graph, _, digest, _ = Fetcher(cache).fetch_source(source)

    # Keep sidecars and every graph of a multi-component model together.
    output.symlink_to(graph.parent.resolve(), target_is_directory=True)
    print(f"Verified ONNX input ({digest})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
