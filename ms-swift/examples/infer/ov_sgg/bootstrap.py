"""Put this package and the ms-swift root on sys.path."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
MS_SWIFT_ROOT = PACKAGE_ROOT.parents[2]


def install() -> None:
    for path in (str(PACKAGE_ROOT), str(MS_SWIFT_ROOT)):
        if path not in sys.path:
            sys.path.insert(0, path)
