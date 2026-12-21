"""Smoke test: every core library imports and the package is importable."""

import importlib

import pytest



@pytest.mark.parametrize(
    "module",
    ["numpy", "scipy", "pandas", "cv2", "PIL", "matplotlib", "ezdxf", "torch"],
)
def test_core_library_imports(module):
    importlib.import_module(module)


def test_package_imports():
    import sketch2cad

    assert sketch2cad.__version__
