"""Make the `delegent_harness` package importable when pytest is run from this
directory (or, with ``python -m pytest``, from ``implementations/delegent``)."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))