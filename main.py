#!/usr/bin/env python3
"""sd.cpp-webui - entry point.

Thin wrapper: all wiring lives in modules.app.
"""

import sys

from modules.app import main

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
