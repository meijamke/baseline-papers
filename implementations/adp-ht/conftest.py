"""pytest bootstrap: make the ``adp_ht`` package importable when tests are run
from any working directory (e.g. ``pytest implementations/adp-ht``)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
