"""
Importable feature engineering utilities.
Re-exports build_features() and HOLIDAYS_2025 from 03_features.py.
"""

import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "features_module",
    os.path.join(os.path.dirname(__file__), "03_features.py"),
)
_mod = importlib.util.module_from_spec(_spec)

# Prevent the if __name__ == "__main__" block from running on import
_mod.__name__ = "features_module"
_spec.loader.exec_module(_mod)

build_features = _mod.build_features
HOLIDAYS_2025 = _mod.HOLIDAYS_2025

__all__ = ["build_features", "HOLIDAYS_2025"]
