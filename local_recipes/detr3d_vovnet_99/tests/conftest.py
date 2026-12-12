"""Load only this local recipe, without a model catalog entry."""

import importlib
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))

    def load(name):
        # Other model tests also import modules named calibration, surgery and compile.
        for module in ("surgery", "calibration", "performance", "compile", "accuracy", "validate", "run"):
            found = sys.modules.get(module)
            if found and Path(found.__file__).parent != SCRIPTS:
                monkeypatch.delitem(sys.modules, module)
        return importlib.import_module(name)

    return load
