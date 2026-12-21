"""Make the ``routeweaver`` package importable when running pytest from this repo."""

import os
import sys

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_DIR = os.path.dirname(_TESTS_DIR)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)