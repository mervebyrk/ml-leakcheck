"""Allow ``python -m ml_leakcheck``."""

import sys

from ml_leakcheck.cli import main

sys.exit(main())
