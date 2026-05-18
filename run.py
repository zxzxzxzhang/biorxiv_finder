#!/usr/bin/env python3
"""Convenience wrapper so you can run from the project root.

Equivalent to: python -m biorxiv_finder.cli ...
"""

import sys
from biorxiv_finder.cli import main


if __name__ == "__main__":
    sys.exit(main())
