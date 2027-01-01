"""Local inspection of the optional Modal entry point (no remote execution)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

modal = pytest.importorskip("modal")

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "experiments" / "modal_a10_pilot.py"


def _load_modal_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("modal_a10_pilot", MODAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_modal_pilot_is_bounded_and_specifies_environment_and_sources() -> None:
    module = _load_modal_script()
    assert module.PILOT_GPU == "A10"
    assert module.PILOT_TIMEOUT_SECONDS == 1800
    assert module.PILOT_MAX_CONTAINERS == 1
    assert module.PILOT_RETRIES == 0
    assert module.PILOT_TORCH_VERSION == "2.16.0"
    assert module.PILOT_EXPECTED_GPU_NAME_SUBSTRING == "A10"
    assert module.PILOT_EXPECTED_GPU_CAPABILITY == "8.6"
    assert module.APP_NAME == "efficient-deep-learning-a10-pilot"
    assert isinstance(module.app, modal.App)
    assert isinstance(module.image, modal.Image)
    assert isinstance(module.run_a10_pilot, modal.Function)
    assert module.run_a10_pilot._spec_.gpus == "A10"
    assert callable(module.main)

    source = MODAL_SCRIPT.read_text(encoding="utf-8")
    assert "timeout=PILOT_TIMEOUT_SECONDS" in source
    assert "max_containers=PILOT_MAX_CONTAINERS" in source
    assert "retries=PILOT_RETRIES" in source
    assert "gpu=PILOT_GPU" in source
    assert 'uv_pip_install(f"torch=={PILOT_TORCH_VERSION}")' in source
    assert 'REPO_ROOT / "src"' in source
    assert 'REPO_ROOT / "results" / "analytical" / "primary_predictions.csv"' in source
    assert "diagnostic_predictions.csv" not in source
    assert "include_diagnostic=False" in source
    assert "PILOT_EXPECTED_GPU_CAPABILITY = \"8.6\"" in source
    assert "@app.local_entrypoint()" in source
    # The remote function body must not be executed during import and no
    # credentials or secrets are stored in the script.
    assert "modal.Secret" not in source
