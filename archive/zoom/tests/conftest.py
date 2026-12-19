"""Declare optional backends without modifying study tests frozen before evaluation."""

import pytest

# Each of these files imports torch directly, or through an evaluation module during
# collection. The remaining files may mix pure numerical tests and local importorskip.
TORCH_AT_IMPORT = frozenset(
    f"test_{name}.py"
    for name in (
        "azalea",
        "density",
        "enumeration_model",
        "intent_grade",
        "junction",
        "junction_bound",
        "lead",
        "magnolia",
        "matching",
        "occlusion",
        "occlusion_field",
        "occlusion_limits",
        "occlusion_live",
        "occlusion_sparse",
        "occlusion_view",
        "plural_grade",
        "pupil_grade",
        "rapid_cost",
        "rates_view",
        "recall",
        "river_grade",
        "scope_pair_fit",
        "second",
        "twins_fit",
        "twins_read",
        "voice_fit",
    )
)


class WithTorch(pytest.Module):
    def collect(self):
        pytest.importorskip("torch", exc_type=ModuleNotFoundError)
        return super().collect()


class WithMLX(pytest.Module):
    def collect(self):
        pytest.importorskip("mlx.core", exc_type=ModuleNotFoundError)
        return super().collect()


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    if module_path.name in TORCH_AT_IMPORT:
        return WithTorch.from_parent(parent, path=module_path)
    if module_path.name in {
        "test_clerk_grade.py",
        "test_linden_net.py",
        "test_lobelia_net.py",
        "test_myrtle.py",
        "test_myrtle_bucket.py",
        "test_sumac_net.py",
    }:
        return WithMLX.from_parent(parent, path=module_path)
    return None
