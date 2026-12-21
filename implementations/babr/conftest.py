"""pytest bootstrap: make the ``babr`` package importable when tests are run
from any working directory (e.g. ``pytest implementations/babr``)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
